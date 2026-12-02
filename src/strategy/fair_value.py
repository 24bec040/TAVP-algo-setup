"""
Fair Value & Lead-Lag Microprice Engine.
Computes order book microprice on Binance (leader) and Delta (follower)
and calculates the high-frequency lead-lag divergence signal.
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple
import math
import time


@dataclass
class BookState:
    bid_price: float
    bid_qty: float
    ask_price: float
    ask_qty: float
    timestamp_ns: int

    @property
    def mid_price(self) -> float:
        return (self.bid_price + self.ask_price) / 2.0

    @property
    def spread(self) -> float:
        return self.ask_price - self.bid_price

    @property
    def microprice(self) -> float:
        """
        Microprice formula:
        (bid * ask_qty + ask * bid_qty) / (bid_qty + ask_qty)
        Weights the price toward the side with less depth (stronger opposite pressure).
        """
        total_qty = self.bid_qty + self.ask_qty
        if total_qty <= 0:
            return self.mid_price
        return (self.bid_price * self.ask_qty + self.ask_price * self.bid_qty) / total_qty


@dataclass
class MicropriceSnapshot:
    timestamp_ns: int
    microprice: float
    mid_price: float


class FairValueEngine:
    def __init__(
        self,
        lookback_window_ms: int = 150,
        signal_threshold_bps: float = 0.5,
        weight_binance_lead: float = 0.85,
        history_buffer_sec: float = 5.0,
    ):
        self.lookback_window_ns = int(lookback_window_ms * 1_000_000)
        self.signal_threshold_bps = signal_threshold_bps
        self.weight_binance_lead = weight_binance_lead
        self.history_buffer_ns = int(history_buffer_sec * 1_000_000_000)

        self.binance_state: Optional[BookState] = None
        self.delta_state: Optional[BookState] = None

        # Ring buffers for historical microprices
        self.binance_history: deque[MicropriceSnapshot] = deque()
        self.delta_history: deque[MicropriceSnapshot] = deque()

    def update_binance(
        self,
        bid_price: float,
        bid_qty: float,
        ask_price: float,
        ask_qty: float,
        timestamp_ns: Optional[int] = None,
    ) -> BookState:
        if timestamp_ns is None:
            timestamp_ns = time.time_ns()

        state = BookState(
            bid_price=bid_price,
            bid_qty=bid_qty,
            ask_price=ask_price,
            ask_qty=ask_qty,
            timestamp_ns=timestamp_ns,
        )
        self.binance_state = state
        self._append_history(self.binance_history, state.microprice, state.mid_price, timestamp_ns)
        return state

    def update_delta(
        self,
        bid_price: float,
        bid_qty: float,
        ask_price: float,
        ask_qty: float,
        timestamp_ns: Optional[int] = None,
    ) -> BookState:
        if timestamp_ns is None:
            timestamp_ns = time.time_ns()

        state = BookState(
            bid_price=bid_price,
            bid_qty=bid_qty,
            ask_price=ask_price,
            ask_qty=ask_qty,
            timestamp_ns=timestamp_ns,
        )
        self.delta_state = state
        self._append_history(self.delta_history, state.microprice, state.mid_price, timestamp_ns)
        return state

    def _append_history(
        self,
        history: deque[MicropriceSnapshot],
        microprice: float,
        mid_price: float,
        timestamp_ns: int,
    ) -> None:
        history.append(MicropriceSnapshot(timestamp_ns, microprice, mid_price))
        cutoff = timestamp_ns - self.history_buffer_ns
        while history and history[0].timestamp_ns < cutoff:
            history.popleft()

    def _get_past_microprice(
        self, history: deque[MicropriceSnapshot], target_ns: int
    ) -> Optional[float]:
        if not history:
            return None
        # Binary search or scan for the snapshot closest to target_ns but <= target_ns
        # Since history is sorted by timestamp_ns, we can search backwards
        best = history[0]
        for item in reversed(history):
            if item.timestamp_ns <= target_ns:
                return item.microprice
            best = item
        return best.microprice

    def compute_signal(
        self, current_time_ns: Optional[int] = None
    ) -> Tuple[float, float, float]:
        """
        Computes the lead-lag alpha signal.
        Returns:
            signal_bps: Leader return minus follower return over lookback window (in basis points)
            signal_ticks: Signal converted to price ticks / dollar change
            fair_price: Predicted fair value of Delta price
        """
        if self.binance_state is None or self.delta_state is None:
            return 0.0, 0.0, 0.0

        if current_time_ns is None:
            current_time_ns = max(
                self.binance_state.timestamp_ns, self.delta_state.timestamp_ns
            )

        target_past_ns = current_time_ns - self.lookback_window_ns

        past_binance_mp = self._get_past_microprice(self.binance_history, target_past_ns)
        past_delta_mp = self._get_past_microprice(self.delta_history, target_past_ns)

        if past_binance_mp is None or past_delta_mp is None or past_binance_mp <= 0 or past_delta_mp <= 0:
            return 0.0, 0.0, self.delta_state.mid_price

        # Binance return over lookback (Leader)
        binance_current_mp = self.binance_state.microprice
        binance_ret = (binance_current_mp - past_binance_mp) / past_binance_mp

        # Delta return over lookback (Follower)
        delta_current_mp = self.delta_state.microprice
        delta_ret = (delta_current_mp - past_delta_mp) / past_delta_mp

        # Lead-lag divergence: what Binance did that Delta hasn't done yet
        lead_lag_ret = (binance_ret - delta_ret)
        signal_bps = lead_lag_ret * 10_000.0  # Convert to basis points

        # Dollar impact on Delta
        signal_dollars = lead_lag_ret * self.delta_state.mid_price

        # Fair price = Delta mid + leader-weighted expected convergence move
        fair_price = self.delta_state.mid_price + (self.weight_binance_lead * signal_dollars)

        return signal_bps, signal_dollars, fair_price
