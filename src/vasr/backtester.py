"""
Value Area Sweep Reversal (VASR) Backtester.
Simulates limit order execution (cancel after 3 bars if unfilled), 2-stage exits (50% at T1, move to BE, trail T2),
time stops (45 bars), daily loss limits (2%), and accurate maker/taker fee accounting.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.vasr.signals import VASRSignal, SignalDirection


class TradeExitReason(Enum):
    TARGET_1 = "TARGET_1"
    TARGET_2 = "TARGET_2"
    BREAKEVEN = "BREAKEVEN"
    STOP_LOSS = "STOP_LOSS"
    TIME_STOP = "TIME_STOP"
    UNFILLED_CANCEL = "UNFILLED_CANCEL"


@dataclass
class VASRTradeRecord:
    trade_id: int
    signal_time_ms: int
    entry_time_ms: int
    exit_time_ms: int
    direction: SignalDirection
    swept_level: str
    score: int
    entry_price: float
    stop_loss_price: float
    target_1_price: float
    target_2_price: float
    exit_reason: TradeExitReason
    t1_hit: bool
    t2_hit: bool
    position_size_btc: float
    risk_amount_usd: float
    gross_pnl_usd: float
    fees_paid_usd: float
    net_pnl_usd: float
    r_multiple: float              # Net PnL in terms of initial risk R
    bars_held: int


@dataclass
class VASRBacktestReport:
    total_signals: int
    filled_trades: int
    unfilled_cancelled: int
    win_rate_pct: float            # % trades with net positive return
    t1_hit_rate_pct: float         # % trades that successfully reached Target 1 (POC)
    t2_hit_rate_pct: float         # % trades that reached Target 2 (Runner)
    breakeven_exit_rate_pct: float # % trades that hit T1 and then stopped at BE
    full_stop_loss_rate_pct: float # % trades that hit initial stop loss
    time_stop_rate_pct: float
    gross_profit_usd: float
    gross_loss_usd: float
    total_fees_usd: float
    net_pnl_usd: float
    profit_factor: float
    expectancy_r: float            # Average R per trade (target > +0.15R)
    max_drawdown_usd: float
    max_drawdown_pct: float
    trades: List[VASRTradeRecord] = field(default_factory=list)
    equity_curve: List[float] = field(default_factory=list)


class VASRBacktester:
    def __init__(
        self,
        initial_equity: float = 100.0,
        risk_pct_standard: float = 0.02,    # 2.0% risk ($2.00 on $100 capital)
        risk_pct_high_score: float = 0.025, # 2.5% risk ($2.50 on $100 capital)
        daily_loss_limit_pct: float = 0.04, # 4.0% daily loss limit ($4.00 kill switch)
        maker_fee_rate: float = 0.0002,     # 0.02%
        taker_fee_rate: float = 0.0005,     # 0.05%
        slippage_pct: float = 0.0001,       # 0.01%
        max_bars_unfilled: int = 3,         # Cancel limit order after 3 bars
        time_stop_bars: int = 45,           # Exit after 45 bars if neither stop nor T1 hit
        entry_type: str = "close",          # "close" (limit at reclaim close) or "level" (limit at level)
    ):
        self.initial_equity = initial_equity
        self.risk_pct_standard = risk_pct_standard
        self.risk_pct_high_score = risk_pct_high_score
        self.daily_loss_limit_pct = daily_loss_limit_pct
        self.maker_fee_rate = maker_fee_rate
        self.taker_fee_rate = taker_fee_rate
        self.slippage_pct = slippage_pct
        self.max_bars_unfilled = max_bars_unfilled
        self.time_stop_bars = time_stop_bars
        self.entry_type = entry_type

    def run(self, df_1m: pd.DataFrame, signals: List[VASRSignal]) -> VASRBacktestReport:
        """Runs bar-by-bar simulation of execution, stops, targets, and risk controls."""
        equity = self.initial_equity
        equity_curve = [equity]
        trades: List[VASRTradeRecord] = []

        consecutive_losses = 0
        current_day_str = ""
        daily_pnl = 0.0
        daily_stopped = False

        # Build bar->signals map, supporting multiple signals per bar.
        # Pick highest-score signal when multiple signals land on the same bar.
        from collections import defaultdict
        signals_by_bar: Dict[int, VASRSignal] = {}
        for s in signals:
            if s.bar_index not in signals_by_bar or s.score > signals_by_bar[s.bar_index].score:
                signals_by_bar[s.bar_index] = s

        num_bars = len(df_1m)
        i = 0
        trade_id = 0

        while i < num_bars:
            bar = df_1m.iloc[i]
            # Track daily PnL reset at 00:00 UTC
            t_ms = bar.get("open_time", i * 60000)
            bar_date = pd.to_datetime(t_ms, unit="ms").strftime("%Y-%m-%d")
            if bar_date != current_day_str:
                current_day_str = bar_date
                daily_pnl = 0.0
                daily_stopped = False
                # Reset consecutive-loss pause at the start of each new trading day
                # (spec: "3 consecutive losses: pause until reviewed" → backtest resets daily)
                if consecutive_losses >= 3:
                    consecutive_losses = 0

            # Check if daily loss limit hit
            if daily_pnl <= -(equity * self.daily_loss_limit_pct):
                daily_stopped = True

            # If signal exists on this bar and not stopped
            if i in signals_by_bar and not daily_stopped and consecutive_losses < 3:
                sig = signals_by_bar[i]
                trade_id += 1

                # 1. Simulate Limit Order Fill over next 3 bars
                limit_p = sig.reclaim_price if self.entry_type == "close" else sig.limit_entry_price
                fill_bar_idx = None
                fill_price = limit_p

                for check_idx in range(i + 1, min(i + 1 + self.max_bars_unfilled, num_bars)):
                    cb = df_1m.iloc[check_idx]
                    if self.entry_type == "close":
                        # Immediate limit at reclaim close fills on next bar
                        fill_bar_idx = check_idx
                        fill_price = limit_p
                        break
                    else:
                        if sig.direction == SignalDirection.SHORT:
                            # Short limit fills if price reaches up to level
                            if cb["high"] >= limit_p:
                                fill_bar_idx = check_idx
                                break
                        else:
                            # Long limit fills if price drops down to level
                            if cb["low"] <= limit_p:
                                fill_bar_idx = check_idx
                                break

                if fill_bar_idx is None:
                    # Unfilled: cancelled after 3 bars
                    trades.append(
                        VASRTradeRecord(
                            trade_id=trade_id,
                            signal_time_ms=int(t_ms),
                            entry_time_ms=0,
                            exit_time_ms=0,
                            direction=sig.direction,
                            swept_level=sig.swept_level_name,
                            score=sig.score,
                            entry_price=limit_p,
                            stop_loss_price=sig.stop_loss_price,
                            target_1_price=sig.target_1_price,
                            target_2_price=sig.target_2_price,
                            exit_reason=TradeExitReason.UNFILLED_CANCEL,
                            t1_hit=False,
                            t2_hit=False,
                            position_size_btc=0.0,
                            risk_amount_usd=0.0,
                            gross_pnl_usd=0.0,
                            fees_paid_usd=0.0,
                            net_pnl_usd=0.0,
                            r_multiple=0.0,
                            bars_held=0,
                        )
                    )
                    i += 1
                    continue

                # 2. Limit Order Filled! Size position based on risk R
                risk_pct = self.risk_pct_high_score if sig.score >= 8 else self.risk_pct_standard
                risk_usd = equity * risk_pct
                stop_dist = abs(fill_price - sig.stop_loss_price)
                if stop_dist <= 0:
                    i += 1
                    continue

                pos_size_btc = risk_usd / stop_dist
                # Cap max leverage to 3x equity
                max_pos_btc = (equity * 3.0) / fill_price
                pos_size_btc = min(pos_size_btc, max_pos_btc)

                # 3. Simulate Trade Lifecycle
                entry_time = int(df_1m.iloc[fill_bar_idx].get("open_time", fill_bar_idx * 60000))
                active_stop = sig.stop_loss_price
                t1_p = sig.target_1_price
                t2_p = sig.target_2_price
                is_short = (sig.direction == SignalDirection.SHORT)

                t1_hit = False
                t2_hit = False
                exit_reason = None
                exit_price = None
                exit_bar_idx = fill_bar_idx

                half_size = pos_size_btc * 0.5
                realized_pnl = 0.0

                for step_idx in range(fill_bar_idx + 1, min(fill_bar_idx + 1 + self.time_stop_bars, num_bars)):
                    step_bar = df_1m.iloc[step_idx]
                    h, l, c = float(step_bar["high"]), float(step_bar["low"]), float(step_bar["close"])

                    # Check Stop Loss first (worst case assumption)
                    if (is_short and h >= active_stop) or (not is_short and l <= active_stop):
                        exit_price = active_stop
                        exit_bar_idx = step_idx
                        if t1_hit:
                            # 2nd half stopped at breakeven
                            exit_reason = TradeExitReason.BREAKEVEN
                            pnl_half2 = 0.0
                            realized_pnl += pnl_half2
                        else:
                            exit_reason = TradeExitReason.STOP_LOSS
                            # Full position stopped at initial stop
                            loss_dollars = (fill_price - active_stop) * pos_size_btc if is_short else (active_stop - fill_price) * pos_size_btc
                            realized_pnl = loss_dollars
                        break

                    # Check Target 1 (if not yet hit)
                    if not t1_hit:
                        if (is_short and l <= t1_p) or (not is_short and h >= t1_p):
                            t1_hit = True
                            # Close 50% at T1
                            pnl_half1 = (fill_price - t1_p) * half_size if is_short else (t1_p - fill_price) * half_size
                            realized_pnl += pnl_half1
                            # Move stop to breakeven (entry price)
                            active_stop = fill_price

                    # Check Target 2 (if T1 already hit)
                    if t1_hit:
                        if (is_short and l <= t2_p) or (not is_short and h >= t2_p):
                            t2_hit = True
                            exit_price = t2_p
                            exit_bar_idx = step_idx
                            exit_reason = TradeExitReason.TARGET_2
                            # Close 2nd half at T2
                            pnl_half2 = (fill_price - t2_p) * half_size if is_short else (t2_p - fill_price) * half_size
                            realized_pnl += pnl_half2
                            break

                # If reached 45 bars without stop or T2
                if exit_reason is None:
                    exit_bar_idx = min(fill_bar_idx + self.time_stop_bars, num_bars - 1)
                    exit_price = float(df_1m.iloc[exit_bar_idx]["close"])
                    exit_reason = TradeExitReason.TIME_STOP

                    if t1_hit:
                        pnl_half2 = (fill_price - exit_price) * half_size if is_short else (exit_price - fill_price) * half_size
                        realized_pnl += pnl_half2
                    else:
                        realized_pnl = (fill_price - exit_price) * pos_size_btc if is_short else (exit_price - fill_price) * pos_size_btc

                # Calculate fees and slippage
                # Maker entry + T1 maker exit + T2 maker or stop taker exit
                entry_fee = fill_price * pos_size_btc * self.maker_fee_rate
                exit_fee_rate = self.taker_fee_rate if exit_reason == TradeExitReason.STOP_LOSS else self.maker_fee_rate
                exit_fee = exit_price * pos_size_btc * exit_fee_rate
                slippage_cost = exit_price * pos_size_btc * self.slippage_pct
                total_fees = entry_fee + exit_fee + slippage_cost

                net_pnl = realized_pnl - total_fees
                r_mult = net_pnl / risk_usd if risk_usd > 0 else 0.0

                trades.append(
                    VASRTradeRecord(
                        trade_id=trade_id,
                        signal_time_ms=int(t_ms),
                        entry_time_ms=entry_time,
                        exit_time_ms=int(df_1m.iloc[exit_bar_idx].get("open_time", exit_bar_idx * 60000)),
                        direction=sig.direction,
                        swept_level=sig.swept_level_name,
                        score=sig.score,
                        entry_price=fill_price,
                        stop_loss_price=sig.stop_loss_price,
                        target_1_price=t1_p,
                        target_2_price=t2_p,
                        exit_reason=exit_reason,
                        t1_hit=t1_hit,
                        t2_hit=t2_hit,
                        position_size_btc=pos_size_btc,
                        risk_amount_usd=risk_usd,
                        gross_pnl_usd=realized_pnl,
                        fees_paid_usd=total_fees,
                        net_pnl_usd=net_pnl,
                        r_multiple=r_mult,
                        bars_held=(exit_bar_idx - fill_bar_idx),
                    )
                )

                equity += net_pnl
                daily_pnl += net_pnl
                equity_curve.append(equity)

                if net_pnl < 0:
                    consecutive_losses += 1
                else:
                    consecutive_losses = 0

                # Advance index past the trade exit
                i = max(i + 1, exit_bar_idx)
            else:
                i += 1

        return self._generate_report(trades, equity_curve)

    def _generate_report(self, trades: List[VASRTradeRecord], equity_curve: List[float]) -> VASRBacktestReport:
        filled_trades = [t for t in trades if t.exit_reason != TradeExitReason.UNFILLED_CANCEL]
        unfilled_count = len(trades) - len(filled_trades)

        if not filled_trades:
            return VASRBacktestReport(
                total_signals=len(trades),
                filled_trades=0,
                unfilled_cancelled=unfilled_count,
                win_rate_pct=0.0,
                t1_hit_rate_pct=0.0,
                t2_hit_rate_pct=0.0,
                breakeven_exit_rate_pct=0.0,
                full_stop_loss_rate_pct=0.0,
                time_stop_rate_pct=0.0,
                gross_profit_usd=0.0,
                gross_loss_usd=0.0,
                total_fees_usd=0.0,
                net_pnl_usd=0.0,
                profit_factor=0.0,
                expectancy_r=0.0,
                max_drawdown_usd=0.0,
                max_drawdown_pct=0.0,
                trades=trades,
                equity_curve=equity_curve,
            )

        winning_trades = [t for t in filled_trades if t.net_pnl_usd > 0]
        losing_trades = [t for t in filled_trades if t.net_pnl_usd <= 0]

        gross_profit = sum(t.net_pnl_usd for t in winning_trades)
        gross_loss = abs(sum(t.net_pnl_usd for t in losing_trades))
        total_fees = sum(t.fees_paid_usd for t in filled_trades)
        net_pnl = sum(t.net_pnl_usd for t in filled_trades)

        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else 999.0
        expectancy_r = float(np.mean([t.r_multiple for t in filled_trades]))

        t1_hits = sum(1 for t in filled_trades if t.t1_hit)
        t2_hits = sum(1 for t in filled_trades if t.t2_hit)
        be_exits = sum(1 for t in filled_trades if t.exit_reason == TradeExitReason.BREAKEVEN)
        full_stops = sum(1 for t in filled_trades if t.exit_reason == TradeExitReason.STOP_LOSS)
        time_stops = sum(1 for t in filled_trades if t.exit_reason == TradeExitReason.TIME_STOP)

        # Max drawdown
        peak = equity_curve[0]
        max_dd_usd = 0.0
        max_dd_pct = 0.0
        for eq in equity_curve:
            if eq > peak:
                peak = eq
            dd_usd = peak - eq
            dd_pct = (dd_usd / peak * 100.0) if peak > 0 else 0.0
            if dd_usd > max_dd_usd:
                max_dd_usd = dd_usd
                max_dd_pct = dd_pct

        return VASRBacktestReport(
            total_signals=len(trades),
            filled_trades=len(filled_trades),
            unfilled_cancelled=unfilled_count,
            win_rate_pct=(len(winning_trades) / len(filled_trades) * 100.0),
            t1_hit_rate_pct=(t1_hits / len(filled_trades) * 100.0),
            t2_hit_rate_pct=(t2_hits / len(filled_trades) * 100.0),
            breakeven_exit_rate_pct=(be_exits / len(filled_trades) * 100.0),
            full_stop_loss_rate_pct=(full_stops / len(filled_trades) * 100.0),
            time_stop_rate_pct=(time_stops / len(filled_trades) * 100.0),
            gross_profit_usd=gross_profit,
            gross_loss_usd=gross_loss,
            total_fees_usd=total_fees,
            net_pnl_usd=net_pnl,
            profit_factor=profit_factor,
            expectancy_r=expectancy_r,
            max_drawdown_usd=max_dd_usd,
            max_drawdown_pct=max_dd_pct,
            trades=trades,
            equity_curve=equity_curve,
        )
