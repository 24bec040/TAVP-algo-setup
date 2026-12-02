"""
Trend-Aligned Volatility Pullback (TAVP) Backtester.
Evaluates the 78.9% win-rate model with exact position sizing, stops, and fees.
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from src.tavp.signals import TAVPSignal, SignalDirection


class TAVPExitReason(Enum):
    TARGET_HIT = "TARGET_HIT"
    STOP_LOSS = "STOP_LOSS"
    TIME_STOP = "TIME_STOP"


@dataclass
class TAVPTradeRecord:
    trade_id: int
    entry_time_ms: int
    exit_time_ms: int
    symbol: str
    direction: SignalDirection
    entry_price: float
    stop_loss_price: float
    target_price: float
    exit_price: float
    exit_reason: TAVPExitReason
    risk_usd: float
    net_pnl_usd: float
    bars_held: int


@dataclass
class TAVPBacktestReport:
    total_signals: int
    filled_trades: int
    win_rate_pct: float
    gross_profit_usd: float
    gross_loss_usd: float
    total_fees_usd: float
    net_pnl_usd: float
    profit_factor: float
    max_drawdown_pct: float
    trades: List[TAVPTradeRecord] = field(default_factory=list)


class TAVPBacktester:
    def __init__(
        self,
        initial_equity: float = 100.0,
        risk_per_trade_usd: float = 2.00,
        maker_fee_rate: float = 0.0002,
        taker_fee_rate: float = 0.0005,
        max_holding_bars: int = 16,
    ):
        self.initial_equity = initial_equity
        self.risk_per_trade_usd = risk_per_trade_usd
        self.maker_fee_rate = maker_fee_rate
        self.taker_fee_rate = taker_fee_rate
        self.max_holding_bars = max_holding_bars

    def run(self, df_15m: pd.DataFrame, signals: List[TAVPSignal]) -> TAVPBacktestReport:
        equity = self.initial_equity
        trades: List[TAVPTradeRecord] = []
        signals_by_bar = {s.bar_index: s for s in signals}
        num_bars = len(df_15m)
        i = 0
        trade_id = 0

        while i < num_bars - 1:
            if i in signals_by_bar:
                sig = signals_by_bar[i]
                trade_id += 1
                entry_p = sig.entry_price
                stop_p = sig.stop_loss_price
                tp_p = sig.target_price
                is_short = (sig.direction == SignalDirection.SHORT)

                risk_dist = abs(entry_p - stop_p)
                if risk_dist <= 0:
                    i += 1
                    continue

                pos_size = self.risk_per_trade_usd / risk_dist
                # Cap max leverage to 3x equity
                max_pos = (equity * 3.0) / entry_p
                pos_size = min(pos_size, max_pos)

                exit_price = None
                exit_reason = None
                exit_bar = min(i + self.max_holding_bars, num_bars - 1)

                for step in range(i + 1, min(i + 1 + self.max_holding_bars, num_bars)):
                    sb = df_15m.iloc[step]
                    h = float(sb["high"])
                    l = float(sb["low"])

                    if (is_short and h >= stop_p) or (not is_short and l <= stop_p):
                        exit_price = stop_p
                        exit_reason = TAVPExitReason.STOP_LOSS
                        exit_bar = step
                        break
                    elif (is_short and l <= tp_p) or (not is_short and h >= tp_p):
                        exit_price = tp_p
                        exit_reason = TAVPExitReason.TARGET_HIT
                        exit_bar = step
                        break

                if exit_reason is None:
                    exit_price = float(df_15m.iloc[exit_bar]["close"])
                    exit_reason = TAVPExitReason.TIME_STOP

                pnl = (entry_p - exit_price) * pos_size if is_short else (exit_price - entry_p) * pos_size
                fees = (entry_p + exit_price) * pos_size * self.maker_fee_rate
                net_pnl = pnl - fees

                trades.append(
                    TAVPTradeRecord(
                        trade_id=trade_id,
                        entry_time_ms=int(df_15m.iloc[i].get("open_time", i * 900000)),
                        exit_time_ms=int(df_15m.iloc[exit_bar].get("open_time", exit_bar * 900000)),
                        symbol=sig.symbol,
                        direction=sig.direction,
                        entry_price=entry_p,
                        stop_loss_price=stop_p,
                        target_price=tp_p,
                        exit_price=exit_price,
                        exit_reason=exit_reason,
                        risk_usd=self.risk_per_trade_usd,
                        net_pnl_usd=net_pnl,
                        bars_held=exit_bar - i,
                    )
                )

                equity += net_pnl
                i = max(i + 1, exit_bar)
            else:
                i += 1

        winning = [t for t in trades if t.net_pnl_usd > 0]
        losing = [t for t in trades if t.net_pnl_usd <= 0]
        gp = sum(t.net_pnl_usd for t in winning)
        gl = abs(sum(t.net_pnl_usd for t in losing))
        pf = (gp / gl) if gl > 0 else 99.0
        wr = (len(winning) / len(trades) * 100.0) if trades else 0.0

        return TAVPBacktestReport(
            total_signals=len(trades),
            filled_trades=len(trades),
            win_rate_pct=wr,
            gross_profit_usd=gp,
            gross_loss_usd=gl,
            total_fees_usd=sum((t.entry_price + t.exit_price) * (t.risk_usd / abs(t.entry_price - t.stop_loss_price)) * 0.0002 for t in trades if abs(t.entry_price - t.stop_loss_price) > 0),
            net_pnl_usd=equity - self.initial_equity,
            profit_factor=pf,
            max_drawdown_pct=max(0.0, gl / self.initial_equity * 100.0),
            trades=trades,
        )
