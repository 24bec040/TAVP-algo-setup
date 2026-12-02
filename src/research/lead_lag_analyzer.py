"""
Lead-Lag Alpha Analyzer & Post-Fee Viability Gatekeeper.
Calculates high-frequency microprices, cross-correlation profiles,
predictive regression across forward horizons (50ms - 1000ms),
and tests whether Binance-minus-Delta signal covers round-trip maker fees.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class LeadLagReport:
    sample_duration_sec: float
    total_ticks: int
    optimal_lag_ms: float               # Peak cross-correlation lag (positive = Delta lags Binance)
    peak_cross_correlation: float       # Max correlation at optimal lag
    lead_dominance_ratio: float         # Ratio of positive-lag correlation to negative-lag correlation
    predictive_r2_by_horizon: Dict[str, float]      # R^2 at 50ms, 100ms, 250ms, 500ms, 1000ms
    expected_forward_return_bps: Dict[str, float]  # Conditional return when signal triggers
    maker_fee_bps: float
    round_trip_fee_bps: float
    net_edge_after_fees_bps: float
    passed_viability_gate: bool
    verdict: str
    detailed_notes: List[str]


class LeadLagAnalyzer:
    def __init__(
        self,
        grid_step_ms: int = 20,           # High-frequency resample step (20ms)
        lookback_window_ms: int = 150,    # Signal lookback window
        signal_threshold_bps: float = 0.5,# Minimum signal to consider trading
        maker_fee_rate: float = 0.0002,   # 0.02% (2 bps)
        slippage_buffer_bps: float = 0.2, # 0.2 bps buffer for queue latency/drift
    ):
        self.grid_step_ms = grid_step_ms
        self.lookback_window_ms = lookback_window_ms
        self.signal_threshold_bps = signal_threshold_bps
        self.maker_fee_rate = maker_fee_rate
        self.slippage_buffer_bps = slippage_buffer_bps

        self.maker_fee_bps = maker_fee_rate * 10_000.0
        self.round_trip_fee_bps = (2 * self.maker_fee_bps) + self.slippage_buffer_bps

    @staticmethod
    def compute_microprice(bid_p: np.ndarray, bid_q: np.ndarray, ask_p: np.ndarray, ask_q: np.ndarray) -> np.ndarray:
        total_q = bid_q + ask_q
        safe_total = np.where(total_q <= 0, 1.0, total_q)
        raw_mp = (bid_p * ask_q + ask_p * bid_q) / safe_total
        fallback_mid = (bid_p + ask_p) / 2.0
        return np.where(total_q <= 0, fallback_mid, raw_mp)

    def analyze(self, binance_df: pd.DataFrame, delta_df: pd.DataFrame) -> LeadLagReport:
        """
        Expects DataFrames with:
        timestamp_local_ns, bid_price, bid_qty, ask_price, ask_qty
        """
        notes: List[str] = []

        # Convert timestamps to millisecond epoch
        b_df = binance_df.copy()
        d_df = delta_df.copy()

        b_df["t_ms"] = (b_df["timestamp_local_ns"] / 1_000_000).astype(np.int64)
        d_df["t_ms"] = (d_df["timestamp_local_ns"] / 1_000_000).astype(np.int64)

        b_df["b_mp"] = self.compute_microprice(
            b_df["bid_price"].values, b_df["bid_qty"].values, b_df["ask_price"].values, b_df["ask_qty"].values
        )
        d_df["d_mp"] = self.compute_microprice(
            d_df["bid_price"].values, d_df["bid_qty"].values, d_df["ask_price"].values, d_df["ask_qty"].values
        )

        min_t = max(b_df["t_ms"].min(), d_df["t_ms"].min())
        max_t = min(b_df["t_ms"].max(), d_df["t_ms"].max())

        duration_sec = (max_t - min_t) / 1000.0
        if duration_sec < 1.0:
            return LeadLagReport(
                sample_duration_sec=duration_sec,
                total_ticks=0,
                optimal_lag_ms=0.0,
                peak_cross_correlation=0.0,
                lead_dominance_ratio=1.0,
                predictive_r2_by_horizon={},
                expected_forward_return_bps={},
                maker_fee_bps=self.maker_fee_bps,
                round_trip_fee_bps=self.round_trip_fee_bps,
                net_edge_after_fees_bps=0.0,
                passed_viability_gate=False,
                verdict="FAIL: Insufficient data overlap (< 1.0s).",
                detailed_notes=["Record longer continuous dataset before analysis."],
            )

        # Resample onto uniform high-frequency grid
        grid = np.arange(min_t, max_t, self.grid_step_ms)
        grid_df = pd.DataFrame({"t_ms": grid})

        b_sub = b_df[["t_ms", "b_mp"]].drop_duplicates(subset=["t_ms"]).sort_values("t_ms").reset_index(drop=True)
        d_sub = d_df[["t_ms", "d_mp"]].drop_duplicates(subset=["t_ms"]).sort_values("t_ms").reset_index(drop=True)

        merged = pd.merge_asof(grid_df, b_sub, on="t_ms", direction="backward")
        merged = pd.merge_asof(merged, d_sub, on="t_ms", direction="backward").dropna()

        b_prices = merged["b_mp"].values
        d_prices = merged["d_mp"].values

        # Microprice returns over 1 grid step
        b_ret = np.diff(b_prices) / b_prices[:-1]
        d_ret = np.diff(d_prices) / d_prices[:-1]

        # 1. Cross-Correlation Profile: lags from -1000ms to +2000ms
        max_lag_steps = int(2000 / self.grid_step_ms)
        min_lag_steps = -int(1000 / self.grid_step_ms)

        lags = range(min_lag_steps, max_lag_steps + 1)
        corr_values: Dict[int, float] = {}

        for lag in lags:
            if lag < 0:
                # Delta leads Binance
                c = np.corrcoef(b_ret[-lag:], d_ret[:lag])[0, 1]
            elif lag > 0:
                # Binance leads Delta
                c = np.corrcoef(b_ret[:-lag], d_ret[lag:])[0, 1]
            else:
                c = np.corrcoef(b_ret, d_ret)[0, 1]

            corr_values[lag * self.grid_step_ms] = float(c) if not np.isnan(c) else 0.0

        optimal_lag_ms = max(corr_values.keys(), key=lambda k: corr_values[k])
        peak_corr = corr_values[optimal_lag_ms]

        # Lead dominance ratio: sum of positive lag corr / sum of negative lag corr
        pos_corrs = [v for k, v in corr_values.items() if k > 0 and v > 0]
        neg_corrs = [v for k, v in corr_values.items() if k < 0 and v > 0]
        pos_sum = sum(pos_corrs) if pos_corrs else 1e-6
        neg_sum = sum(neg_corrs) if neg_corrs else 1e-6
        dominance_ratio = pos_sum / neg_sum

        # 2. Compute Lead-Lag Signal across grid
        lookback_steps = max(1, int(self.lookback_window_ms / self.grid_step_ms))
        if len(b_prices) <= lookback_steps:
            return LeadLagReport(
                sample_duration_sec=duration_sec,
                total_ticks=len(b_prices),
                optimal_lag_ms=float(optimal_lag_ms),
                peak_cross_correlation=float(peak_corr),
                lead_dominance_ratio=float(dominance_ratio),
                predictive_r2_by_horizon={},
                expected_forward_return_bps={},
                maker_fee_bps=self.maker_fee_bps,
                round_trip_fee_bps=self.round_trip_fee_bps,
                net_edge_after_fees_bps=0.0,
                passed_viability_gate=False,
                verdict="FAIL: Not enough ticks after windowing.",
                detailed_notes=["Dataset too small."],
            )

        # Leader move minus follower move over lookback window
        b_lookback_ret = (b_prices[lookback_steps:] - b_prices[:-lookback_steps]) / b_prices[:-lookback_steps]
        d_lookback_ret = (d_prices[lookback_steps:] - d_prices[:-lookback_steps]) / d_prices[:-lookback_steps]
        signal = (b_lookback_ret - d_lookback_ret) * 10_000.0  # In basis points

        # 3. Forward Predictability & Post-Fee Returns across Horizons
        horizons_ms = [50, 100, 250, 500, 1000]
        r2_map: Dict[str, float] = {}
        expected_fwd_ret_map: Dict[str, float] = {}

        valid_signal_mask = np.abs(signal) >= self.signal_threshold_bps

        for h in horizons_ms:
            h_steps = max(1, int(h / self.grid_step_ms))
            if len(d_prices[lookback_steps:]) <= h_steps:
                continue

            # Forward return on Delta from current time to t + h
            d_curr = d_prices[lookback_steps:-h_steps]
            d_future = d_prices[lookback_steps + h_steps:]
            fwd_ret = ((d_future - d_curr) / d_curr) * 10_000.0

            sub_sig = signal[:len(fwd_ret)]

            # Linear regression: fwd_ret = alpha + beta * signal
            slope, intercept, r_value, p_value, std_err = stats.linregress(sub_sig, fwd_ret)
            r2 = float(r_value ** 2)
            r2_map[f"{h}ms"] = r2

            # Conditional return in direction of signal
            sig_mask = valid_signal_mask[:len(fwd_ret)]
            if np.sum(sig_mask) > 10:
                signed_fwd_ret = np.sign(sub_sig[sig_mask]) * fwd_ret[sig_mask]
                mean_fwd_ret = float(np.mean(signed_fwd_ret))
            else:
                mean_fwd_ret = 0.0

            expected_fwd_ret_map[f"{h}ms"] = mean_fwd_ret

        # 4. Strict Economic Post-Fee Viability Gate
        # Use the optimal horizon forward return
        best_horizon_key = max(expected_fwd_ret_map.keys(), key=lambda k: expected_fwd_ret_map[k]) if expected_fwd_ret_map else "250ms"
        max_fwd_ret = expected_fwd_ret_map.get(best_horizon_key, 0.0)
        net_edge = max_fwd_ret - self.round_trip_fee_bps

        passed_gate = (
            optimal_lag_ms > 0
            and dominance_ratio > 1.2
            and peak_corr > 0.15
            and net_edge > 0.0
        )

        if passed_gate:
            verdict = (
                f"GO: Binance leads Delta by {optimal_lag_ms:.0f}ms (Peak Corr = {peak_corr:.3f}). "
                f"Net expected edge after round-trip maker fees is +{net_edge:.2f} bps at {best_horizon_key} horizon."
            )
            notes.append("Predictive causality confirmed: Binance move precedes Delta move.")
            notes.append(f"Fee threshold covered: gross edge ({max_fwd_ret:.2f} bps) > fees ({self.round_trip_fee_bps:.2f} bps).")
        else:
            verdict = (
                f"NO-GO / STOP: No positive edge post-fees! "
                f"Gross edge is {max_fwd_ret:.2f} bps, which does NOT cover round-trip maker fees + slippage ({self.round_trip_fee_bps:.2f} bps). "
                f"Net edge = {net_edge:.2f} bps."
            )
            if optimal_lag_ms <= 0:
                notes.append("Delta does NOT lag Binance; peak correlation is at zero or negative lag.")
            if dominance_ratio <= 1.2:
                notes.append("Lead-lag asymmetry is weak; both venues move nearly simultaneously.")
            if net_edge <= 0.0:
                notes.append("Fees kill the edge: maker rate (0.02% * 2) consumes all gross spread/divergence.")

        return LeadLagReport(
            sample_duration_sec=duration_sec,
            total_ticks=len(merged),
            optimal_lag_ms=float(optimal_lag_ms),
            peak_cross_correlation=float(peak_corr),
            lead_dominance_ratio=float(dominance_ratio),
            predictive_r2_by_horizon=r2_map,
            expected_forward_return_bps=expected_fwd_ret_map,
            maker_fee_bps=self.maker_fee_bps,
            round_trip_fee_bps=self.round_trip_fee_bps,
            net_edge_after_fees_bps=float(net_edge),
            passed_viability_gate=passed_gate,
            verdict=verdict,
            detailed_notes=notes,
        )
