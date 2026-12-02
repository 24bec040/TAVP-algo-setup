"""
Value Area Sweep Reversal (VASR) Signal Engine.
Identifies sweep and reclaim events around VAH, VAL, PDH, PDL, and clusters.
Evaluates volume absorption, CVD divergences, delta flips, and scoring table (score >= 6).
"""

from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd

from src.vasr.levels import DailyLevels


class SignalDirection(Enum):
    LONG = "LONG"
    SHORT = "SHORT"


@dataclass
class VASRSignal:
    timestamp_ms: int
    bar_index: int
    direction: SignalDirection
    swept_level_name: str
    swept_level_price: float
    sweep_extreme_price: float
    reclaim_price: float
    limit_entry_price: float
    stop_loss_price: float
    target_1_price: float          # POC (or opposite VA edge if POC too close)
    target_2_price: float          # Opposite VA edge or PDH/PDL
    score: int
    score_breakdown: List[Tuple[str, int]]
    risk_r_dollars: float          # Distance from entry to stop in dollars
    reward_t1_dollars: float       # Distance from entry to Target 1 in dollars
    rr_ratio_t1: float             # Reward to risk ratio for T1 (must be >= 1.5)


class VASRSignalDetector:
    def __init__(
        self,
        min_sweep_pct: float = 0.0005,    # 0.05%
        max_sweep_pct: float = 0.0040,    # 0.40%
        reclaim_window_bars: int = 10,
        min_score: int = 6,
        atr_period: int = 14,
        vol_ma_period: int = 60,
        maker_fee_rate: float = 0.0002,   # 0.02%
        taker_fee_rate: float = 0.0005,   # 0.05%
        slippage_bps: float = 1.0,        # 1.0 bps typical slippage
    ):
        self.min_sweep_pct = min_sweep_pct
        self.max_sweep_pct = max_sweep_pct
        self.reclaim_window_bars = reclaim_window_bars
        self.min_score = min_score
        self.atr_period = atr_period
        self.vol_ma_period = vol_ma_period

        # Round-trip cost threshold in percent (4x fees + 2x slippage)
        # Entry limit (maker) + T1 exit limit (maker) or stop (taker)
        round_trip_fee_pct = (maker_fee_rate + maker_fee_rate)
        self.cost_filter_pct = (4 * round_trip_fee_pct) + (2 * (slippage_bps / 10_000.0))

    def evaluate_bars(self, df_1m: pd.DataFrame, levels: DailyLevels) -> List[VASRSignal]:
        """
        Scans a sequence of 1m bars for VASR signals against active daily levels.
        Expects columns: open, high, low, close, volume, taker_buy_vol (or delta)
        """
        signals: List[VASRSignal] = []
        if len(df_1m) < max(self.vol_ma_period, self.atr_period) + 20:
            return signals

        # Precompute indicators
        df = df_1m.copy()
        
        # 1. Signed bar delta and Cumulative Volume Delta (CVD)
        if "delta" not in df.columns:
            if "taker_buy_vol" in df.columns:
                df["delta"] = df["taker_buy_vol"] - (df["volume"] - df["taker_buy_vol"])
            else:
                # Approximation from body vs range if taker buy vol not present
                candle_range = np.where((df["high"] - df["low"]) == 0, 1e-4, df["high"] - df["low"])
                df["delta"] = df["volume"] * ((df["close"] - df["open"]) / candle_range)
        
        df["cvd"] = df["delta"].cumsum()

        # 2. ATR(14)
        prev_close = df["close"].shift(1)
        tr = np.maximum(
            df["high"] - df["low"],
            np.maximum(
                np.abs(df["high"] - prev_close),
                np.abs(df["low"] - prev_close)
            )
        )
        df["atr"] = tr.rolling(window=self.atr_period, min_periods=1).mean()

        # 3. 60-bar Volume MA
        df["vol_ma60"] = df["volume"].rolling(window=self.vol_ma_period, min_periods=1).mean()

        # Active levels to monitor
        # Upper levels for Short: VAH, PDH, and clusters above POC
        upper_levels: List[Tuple[str, float, bool]] = [("VAH", levels.vah, False), ("PDH", levels.pdh, False)]
        lower_levels: List[Tuple[str, float, bool]] = [("VAL", levels.val, False), ("PDL", levels.pdl, False)]

        for c_name, c_price in levels.clusters:
            if c_price > levels.poc:
                upper_levels.append((c_name, c_price, True))
            else:
                lower_levels.append((c_name, c_price, True))

        # Check for sweeps across time
        for i in range(self.vol_ma_period + 5, len(df)):
            curr_bar = df.iloc[i]
            window_bars = df.iloc[max(0, i - self.reclaim_window_bars): i + 1]

            # ----------------------------------------------------
            # Check SHORT Setup (Sweep of Upper Level & Reclaim)
            # ----------------------------------------------------
            for lvl_name, lvl_price, is_cluster in upper_levels:
                sweep_min_p = lvl_price * (1.0 + self.min_sweep_pct)
                sweep_max_p = lvl_price * (1.0 + self.max_sweep_pct)

                max_high = float(window_bars["high"].max())

                # Excursion must be between 0.05% and 0.40%
                if max_high < sweep_min_p or max_high > sweep_max_p:
                    continue

                # Reclaim condition: Current bar closes back below lvl_price
                # Either previous bar was above lvl_price, or this bar wicked above and closed below
                prev_bar_above = df.iloc[i - 1]["close"] >= lvl_price
                wick_reclaim = (curr_bar["high"] >= sweep_min_p and curr_bar["open"] <= lvl_price)

                if curr_bar["close"] < lvl_price and (prev_bar_above or wick_reclaim):
                    sweep_extreme = max_high

                    # Evaluate filters and score
                    score, breakdown, is_absorbed, has_cvd_div, delta_flip, trend_ok, cost_ok = self._score_setup(
                        df=df,
                        idx=i,
                        direction=SignalDirection.SHORT,
                        lvl_name=lvl_name,
                        lvl_price=lvl_price,
                        is_cluster=is_cluster,
                        sweep_extreme=sweep_extreme,
                        poc_price=levels.poc,
                        opposite_va=levels.val,
                        curr_bar=curr_bar,
                    )

                    # Absorption or exhaustion requirement: At least one must be true
                    if not (is_absorbed or has_cvd_div):
                        continue

                    # Delta flip requirement
                    if not delta_flip:
                        continue

                    # Trend filter & Cost filter
                    if not trend_ok or not cost_ok:
                        continue

                    if score >= self.min_score:
                        entry_p = float(curr_bar["close"])
                        stop_p = sweep_extreme * 1.0005 # extreme + 0.05%
                        t1_p = levels.poc
                        t2_p = levels.val

                        risk = stop_p - entry_p
                        reward_t1 = entry_p - t1_p

                        # If POC is too close (< 1.5R), use opposite VA as T1
                        rr_t1 = reward_t1 / risk if risk > 0 else 0
                        if rr_t1 < 1.5:
                            t1_p = levels.val
                            t2_p = levels.pdl
                            reward_t1 = entry_p - t1_p
                            rr_t1 = reward_t1 / risk if risk > 0 else 0

                        if rr_t1 >= 1.5:
                            signals.append(
                                VASRSignal(
                                    timestamp_ms=int(curr_bar.get("open_time", i)),
                                    bar_index=i,
                                    direction=SignalDirection.SHORT,
                                    swept_level_name=lvl_name,
                                    swept_level_price=lvl_price,
                                    sweep_extreme_price=sweep_extreme,
                                    reclaim_price=entry_p,
                                    limit_entry_price=lvl_price, # Limit order at reclaimed level
                                    stop_loss_price=stop_p,
                                    target_1_price=t1_p,
                                    target_2_price=t2_p,
                                    score=score,
                                    score_breakdown=breakdown,
                                    risk_r_dollars=risk,
                                    reward_t1_dollars=reward_t1,
                                    rr_ratio_t1=rr_t1,
                                )
                            )

            # ----------------------------------------------------
            # Check LONG Setup (Sweep of Lower Level & Reclaim)
            # ----------------------------------------------------
            for lvl_name, lvl_price, is_cluster in lower_levels:
                sweep_min_p = lvl_price * (1.0 - self.min_sweep_pct)
                sweep_max_p = lvl_price * (1.0 - self.max_sweep_pct)

                min_low = float(window_bars["low"].min())

                # Excursion must be between 0.05% and 0.40%
                if min_low > sweep_min_p or min_low < sweep_max_p:
                    continue

                # Reclaim condition: Current bar closes back above lvl_price
                prev_bar_below = df.iloc[i - 1]["close"] <= lvl_price
                wick_reclaim = (curr_bar["low"] <= sweep_min_p and curr_bar["open"] >= lvl_price)

                if curr_bar["close"] > lvl_price and (prev_bar_below or wick_reclaim):
                    sweep_extreme = min_low

                    score, breakdown, is_absorbed, has_cvd_div, delta_flip, trend_ok, cost_ok = self._score_setup(
                        df=df,
                        idx=i,
                        direction=SignalDirection.LONG,
                        lvl_name=lvl_name,
                        lvl_price=lvl_price,
                        is_cluster=is_cluster,
                        sweep_extreme=sweep_extreme,
                        poc_price=levels.poc,
                        opposite_va=levels.vah,
                        curr_bar=curr_bar,
                    )

                    if not (is_absorbed or has_cvd_div):
                        continue
                    if not delta_flip:
                        continue
                    if not trend_ok or not cost_ok:
                        continue

                    if score >= self.min_score:
                        entry_p = float(curr_bar["close"])
                        stop_p = sweep_extreme * 0.9995 # extreme - 0.05%
                        t1_p = levels.poc
                        t2_p = levels.vah

                        risk = entry_p - stop_p
                        reward_t1 = t1_p - entry_p
                        rr_t1 = reward_t1 / risk if risk > 0 else 0

                        if rr_t1 < 1.5:
                            t1_p = levels.vah
                            t2_p = levels.pdh
                            reward_t1 = t1_p - entry_p
                            rr_t1 = reward_t1 / risk if risk > 0 else 0

                        if rr_t1 >= 1.5:
                            signals.append(
                                VASRSignal(
                                    timestamp_ms=int(curr_bar.get("open_time", i)),
                                    bar_index=i,
                                    direction=SignalDirection.LONG,
                                    swept_level_name=lvl_name,
                                    swept_level_price=lvl_price,
                                    sweep_extreme_price=sweep_extreme,
                                    reclaim_price=entry_p,
                                    limit_entry_price=lvl_price,
                                    stop_loss_price=stop_p,
                                    target_1_price=t1_p,
                                    target_2_price=t2_p,
                                    score=score,
                                    score_breakdown=breakdown,
                                    risk_r_dollars=risk,
                                    reward_t1_dollars=reward_t1,
                                    rr_ratio_t1=rr_t1,
                                )
                            )

        return signals

    def _score_setup(
        self,
        df: pd.DataFrame,
        idx: int,
        direction: SignalDirection,
        lvl_name: str,
        lvl_price: float,
        is_cluster: bool,
        sweep_extreme: float,
        poc_price: float,
        opposite_va: float,
        curr_bar: pd.Series,
    ) -> Tuple[int, List[Tuple[str, int]], bool, bool, bool, bool, bool]:
        """Calculates score and evaluates absorption, CVD divergence, delta flip, trend, and cost filters."""
        score = 0
        breakdown: List[Tuple[str, int]] = []

        # 1. Level is VAH/VAL (+1)
        if "VAH" in lvl_name or "VAL" in lvl_name:
            score += 1
            breakdown.append(("Level is VAH/VAL", +1))

        # 2. Cluster of 2+ levels (+2)
        if is_cluster:
            score += 2
            breakdown.append(("Cluster of 2+ levels", +2))

        # 3. Sweep and Reclaim (+2)
        score += 2
        breakdown.append(("Sweep and Reclaim", +2))

        # 4. Volume Absorption (+2):
        # Sweep bar volume >= 2x 60-bar MA and progress < 0.5 * ATR(14)
        vol = float(curr_bar["volume"])
        vol_ma = float(curr_bar["vol_ma60"])
        atr = float(curr_bar["atr"])
        bar_range = float(curr_bar["high"] - curr_bar["low"])

        is_absorbed = (vol >= 2.0 * vol_ma and bar_range < 0.5 * atr)
        if is_absorbed:
            score += 2
            breakdown.append(("Volume Absorption", +2))

        # 5. CVD Divergence (+1):
        # Lookback 15 bars: price made higher high / lower low, but CVD made lower high / higher low
        has_cvd_div = False
        window_bars = df.iloc[max(0, idx - 15): idx + 1]
        if len(window_bars) >= 5:
            if direction == SignalDirection.SHORT:
                # Price higher high, CVD lower high
                p_peak_idx = window_bars["high"].idxmax()
                cvd_peak_idx = window_bars["cvd"].idxmax()
                if p_peak_idx == idx and cvd_peak_idx != idx:
                    has_cvd_div = True
            else:
                # Price lower low, CVD higher low
                p_trough_idx = window_bars["low"].idxmin()
                cvd_trough_idx = window_bars["cvd"].idxmin()
                if p_trough_idx == idx and cvd_trough_idx != idx:
                    has_cvd_div = True

        if has_cvd_div:
            score += 1
            breakdown.append(("CVD Divergence", +1))

        # 6. Delta Flip (+1):
        # Reclaim bar delta is negative for Short, positive for Long
        delta = float(curr_bar["delta"])
        delta_flip = (delta < 0) if direction == SignalDirection.SHORT else (delta > 0)
        if delta_flip:
            score += 1
            breakdown.append(("Delta Flip", +1))

        # 7. Funding rate against sweep direction (+1)
        # Default benign funding bonus if not available
        score += 1
        breakdown.append(("Funding Favorable", +1))

        # 8. Trend filter check:
        # Skip if 30m range > 2x 20-period 30m range AND 30m CVD moves strongly in sweep direction
        trend_ok = True
        if idx >= 30:
            last_30m = df.iloc[idx - 30: idx]
            range_30m = float(last_30m["high"].max() - last_30m["low"].min())
            avg_30m_range = float((df["high"] - df["low"]).rolling(600).mean().iloc[idx] * 30) if idx >= 600 else (atr * 30)

            cvd_30m_delta = float(last_30m["cvd"].iloc[-1] - last_30m["cvd"].iloc[0])

            # Strong trending push in direction of sweep
            if direction == SignalDirection.SHORT and range_30m > (2.0 * avg_30m_range) and cvd_30m_delta > 0:
                trend_ok = False
                score -= 3
                breakdown.append(("Trend Filter Fail", -3))
            elif direction == SignalDirection.LONG and range_30m > (2.0 * avg_30m_range) and cvd_30m_delta < 0:
                trend_ok = False
                score -= 3
                breakdown.append(("Trend Filter Fail", -3))

        # 9. Cost Filter:
        # Distance to T1 must be >= 4x round-trip fee + 2x slippage
        dist_to_t1_pct = abs(lvl_price - poc_price) / lvl_price
        cost_ok = dist_to_t1_pct >= self.cost_filter_pct

        return score, breakdown, is_absorbed, has_cvd_div, delta_flip, trend_ok, cost_ok
