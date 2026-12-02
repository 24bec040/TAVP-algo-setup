"""
Inventory and Risk Manager.
Manages position limits, Avellaneda-Stoikov inventory reservation price skew,
time-based passive-to-aggressive stops, tick-based adverse stop-loss, and global kill switch.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Tuple
import time


class ExitUrgency(Enum):
    NONE = "NONE"                    # Normal quoting mode
    PASSIVE_UNWIND = "PASSIVE_UNWIND" # Order placed at top-of-book or mid to reduce inventory
    AGGRESSIVE_IOC = "AGGRESSIVE_IOC" # Immediate market / IOC cross spread to flatten immediately


@dataclass
class PositionState:
    net_position: float = 0.0         # Current net contracts/BTC (+ is long, - is short)
    avg_entry_price: float = 0.0      # Weighted average entry price
    last_fill_time_ns: int = 0        # Timestamp of the last position change
    realized_pnl: float = 0.0         # Cumulative realized PnL in USD
    unrealized_pnl: float = 0.0       # Current open PnL in USD
    total_trades: int = 0
    total_volume_btc: float = 0.0


class RiskManager:
    def __init__(
        self,
        max_net_position_btc: float = 0.5,
        inventory_skew_gamma: float = 0.005,
        passive_exit_timeout_sec: float = 5.0,
        aggressive_exit_timeout_sec: float = 15.0,
        stop_loss_ticks: int = 15,
        tick_size: float = 0.50,
        max_daily_loss_usd: float = 100.0,
    ):
        self.max_net_position_btc = max_net_position_btc
        self.inventory_skew_gamma = inventory_skew_gamma
        self.passive_exit_timeout_ns = int(passive_exit_timeout_sec * 1_000_000_000)
        self.aggressive_exit_timeout_ns = int(aggressive_exit_timeout_sec * 1_000_000_000)
        self.stop_loss_ticks = stop_loss_ticks
        self.tick_size = tick_size
        self.max_daily_loss_usd = max_daily_loss_usd

        self.position = PositionState()
        self.kill_switch_active: bool = False
        self.kill_reason: Optional[str] = None

    def on_fill(
        self,
        side: str,       # "BUY" or "SELL"
        price: float,
        qty: float,
        fee_paid: float = 0.0,
        timestamp_ns: Optional[int] = None,
    ) -> None:
        """
        Updates internal position and calculates realized PnL.
        """
        if timestamp_ns is None:
            timestamp_ns = time.time_ns()

        signed_qty = qty if side.upper() == "BUY" else -qty
        prev_pos = self.position.net_position

        self.position.total_trades += 1
        self.position.total_volume_btc += qty
        self.position.realized_pnl -= fee_paid

        if prev_pos == 0.0:
            self.position.net_position = signed_qty
            self.position.avg_entry_price = price
            self.position.last_fill_time_ns = timestamp_ns
        elif (prev_pos > 0 and signed_qty > 0) or (prev_pos < 0 and signed_qty < 0):
            # Adding to position
            new_pos = prev_pos + signed_qty
            self.position.avg_entry_price = (
                (prev_pos * self.position.avg_entry_price) + (signed_qty * price)
            ) / new_pos
            self.position.net_position = new_pos
            self.position.last_fill_time_ns = timestamp_ns
        else:
            # Reducing or flipping position
            closing_qty = min(abs(prev_pos), abs(signed_qty))
            trade_pnl = (price - self.position.avg_entry_price) * closing_qty if prev_pos > 0 else (self.position.avg_entry_price - price) * closing_qty
            self.position.realized_pnl += trade_pnl

            new_pos = prev_pos + signed_qty
            if abs(new_pos) < 1e-6:
                self.position.net_position = 0.0
                self.position.avg_entry_price = 0.0
                self.position.last_fill_time_ns = 0
            elif (prev_pos > 0 and new_pos < 0) or (prev_pos < 0 and new_pos > 0):
                # Position flipped
                self.position.net_position = new_pos
                self.position.avg_entry_price = price
                self.position.last_fill_time_ns = timestamp_ns
            else:
                self.position.net_position = new_pos
                # avg_entry_price unchanged for partial close

        # Check circuit breaker
        total_pnl = self.position.realized_pnl + self.position.unrealized_pnl
        if total_pnl <= -self.max_daily_loss_usd:
            self.kill_switch_active = True
            self.kill_reason = f"Max daily loss exceeded: PnL {total_pnl:.2f} <= -{self.max_daily_loss_usd:.2f}"

    def update_mark_price(self, current_mark_price: float) -> None:
        if self.position.net_position != 0:
            if self.position.net_position > 0:
                self.position.unrealized_pnl = (
                    current_mark_price - self.position.avg_entry_price
                ) * self.position.net_position
            else:
                self.position.unrealized_pnl = (
                    self.position.avg_entry_price - current_mark_price
                ) * abs(self.position.net_position)
        else:
            self.position.unrealized_pnl = 0.0

        total_pnl = self.position.realized_pnl + self.position.unrealized_pnl
        if total_pnl <= -self.max_daily_loss_usd:
            self.kill_switch_active = True
            self.kill_reason = f"Max daily loss exceeded on mark update: PnL {total_pnl:.2f}"

    def compute_inventory_skew(self) -> float:
        """
        Computes price reservation offset in dollars based on inventory:
        skew = - net_position * gamma * volatility_proxy
        When long (net_pos > 0): skew is negative -> lowers both bid & ask prices,
        making bids less likely to fill and asks more aggressive to unload.
        When short (net_pos < 0): skew is positive -> raises prices to buy back.
        """
        # Fraction of max capacity
        pos_ratio = self.position.net_position / self.max_net_position_btc
        skew_dollars = -pos_ratio * (self.inventory_skew_gamma * 1000.0)
        return skew_dollars

    def check_exit_triggers(
        self, current_mid_price: float, current_time_ns: Optional[int] = None
    ) -> Tuple[ExitUrgency, Optional[str]]:
        """
        Checks time stops and hard tick stop-losses.
        Returns (ExitUrgency, reason)
        """
        if self.kill_switch_active:
            return ExitUrgency.AGGRESSIVE_IOC, f"KILL_SWITCH: {self.kill_reason}"

        if self.position.net_position == 0:
            return ExitUrgency.NONE, None

        if current_time_ns is None:
            current_time_ns = time.time_ns()

        # 1. Hard Adverse Tick Stop-Loss
        entry = self.position.avg_entry_price
        adverse_ticks = 0.0
        if self.position.net_position > 0:
            adverse_ticks = (entry - current_mid_price) / self.tick_size
        else:
            adverse_ticks = (current_mid_price - entry) / self.tick_size

        if adverse_ticks >= self.stop_loss_ticks:
            return ExitUrgency.AGGRESSIVE_IOC, f"ADVERSE_STOP: loss of {adverse_ticks:.1f} ticks >= {self.stop_loss_ticks}"

        # 2. Time-based Stops
        elapsed_ns = current_time_ns - self.position.last_fill_time_ns
        if elapsed_ns >= self.aggressive_exit_timeout_ns:
            return ExitUrgency.AGGRESSIVE_IOC, f"TIME_STOP_AGGRESSIVE: held {elapsed_ns/1e9:.1f}s >= {self.aggressive_exit_timeout_ns/1e9:.1f}s"
        elif elapsed_ns >= self.passive_exit_timeout_ns:
            return ExitUrgency.PASSIVE_UNWIND, f"TIME_STOP_PASSIVE: held {elapsed_ns/1e9:.1f}s >= {self.passive_exit_timeout_ns/1e9:.1f}s"

        return ExitUrgency.NONE, None

    def can_quote_bids(self, quote_size: float) -> bool:
        """Checks whether we have room under hard position cap to buy."""
        if self.kill_switch_active:
            return False
        return (self.position.net_position + quote_size) <= self.max_net_position_btc

    def can_quote_asks(self, quote_size: float) -> bool:
        """Checks whether we have room under hard position cap to sell."""
        if self.kill_switch_active:
            return False
        return (self.position.net_position - quote_size) >= -self.max_net_position_btc
