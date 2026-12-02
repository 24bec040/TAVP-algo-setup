"""
Flow Toxicity Filter (VPIN & Trade Flow Imbalance).
Detects informed flow hitting the book. When toxicity spikes,
the quoting engine stops or widens quotes on the toxic side to prevent adverse selection.
"""

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional
import time


class ToxicityAction(Enum):
    ALLOW_BOTH = "ALLOW_BOTH"        # Flow is benign; quote both sides
    PAUSE_BIDS = "PAUSE_BIDS"        # Informed aggressive selling; stop/widen bids
    PAUSE_ASKS = "PAUSE_ASKS"        # Informed aggressive buying; stop/widen asks
    HALT_ALL = "HALT_ALL"            # Extreme volatility / high toxicity; pull all quotes


@dataclass
class VolumeBucket:
    buy_volume: float = 0.0
    sell_volume: float = 0.0
    start_time_ns: int = 0
    end_time_ns: int = 0

    @property
    def total_volume(self) -> float:
        return self.buy_volume + self.sell_volume

    @property
    def imbalance(self) -> float:
        return abs(self.buy_volume - self.sell_volume)

    @property
    def signed_delta(self) -> float:
        return self.buy_volume - self.sell_volume


@dataclass
class TradeEvent:
    price: float
    qty: float
    is_buyer_maker: bool  # True if buyer was maker (aggressor was seller); False if aggressor was buyer
    timestamp_ns: int

    @property
    def is_buyer_aggressor(self) -> bool:
        return not self.is_buyer_maker


class ToxicityFilter:
    def __init__(
        self,
        bucket_volume: float = 5.0,        # Volume per VPIN bucket (e.g. 5 BTC)
        num_buckets: int = 20,             # Number of buckets for rolling VPIN (e.g. 100 BTC total window)
        toxicity_threshold: float = 0.65,  # VPIN cutoff for toxic regime
        imbalance_window_ms: int = 1000,   # High-frequency trade imbalance window
        imbalance_halt_threshold: float = 0.75, # 75% one-sided volume halts that side
    ):
        self.bucket_volume = bucket_volume
        self.num_buckets = num_buckets
        self.toxicity_threshold = toxicity_threshold
        self.imbalance_window_ns = int(imbalance_window_ms * 1_000_000)
        self.imbalance_halt_threshold = imbalance_halt_threshold

        self.current_bucket = VolumeBucket(start_time_ns=time.time_ns())
        self.completed_buckets: deque[VolumeBucket] = deque(maxlen=num_buckets)

        # High-frequency rolling trade queue for immediate microsecond toxicity
        self.recent_trades: deque[TradeEvent] = deque()

    def on_trade(
        self,
        price: float,
        qty: float,
        is_buyer_maker: bool,
        timestamp_ns: Optional[int] = None,
    ) -> None:
        """
        Process a new trade event on Delta or Binance.
        is_buyer_maker: True -> Sell aggressor (hit the bid)
                        False -> Buy aggressor (lifted the ask)
        """
        if timestamp_ns is None:
            timestamp_ns = time.time_ns()

        trade = TradeEvent(
            price=price,
            qty=qty,
            is_buyer_maker=is_buyer_maker,
            timestamp_ns=timestamp_ns,
        )
        self.recent_trades.append(trade)

        # Fill volume buckets
        remaining_qty = qty
        while remaining_qty > 0:
            space_in_bucket = self.bucket_volume - self.current_bucket.total_volume
            fill_qty = min(remaining_qty, space_in_bucket)

            if trade.is_buyer_aggressor:
                self.current_bucket.buy_volume += fill_qty
            else:
                self.current_bucket.sell_volume += fill_qty

            remaining_qty -= fill_qty

            if self.current_bucket.total_volume >= self.bucket_volume:
                self.current_bucket.end_time_ns = timestamp_ns
                self.completed_buckets.append(self.current_bucket)
                self.current_bucket = VolumeBucket(start_time_ns=timestamp_ns)

    def prune_recent_trades(self, current_time_ns: int) -> None:
        cutoff = current_time_ns - self.imbalance_window_ns
        while self.recent_trades and self.recent_trades[0].timestamp_ns < cutoff:
            self.recent_trades.popleft()

    def compute_vpin(self) -> float:
        """
        Volume-Synchronized Probability of Toxicity:
        VPIN = sum(|Buy_i - Sell_i|) / (N * V)
        Ranges between 0.0 (completely balanced) and 1.0 (purely toxic one-directional flow).
        """
        if not self.completed_buckets:
            return 0.0

        total_imbalance = sum(b.imbalance for b in self.completed_buckets)
        total_vol = sum(b.total_volume for b in self.completed_buckets)
        if total_vol <= 0:
            return 0.0
        return total_imbalance / total_vol

    def compute_directional_imbalance(self, current_time_ns: Optional[int] = None) -> float:
        """
        Calculates the immediate signed trade imbalance ratio in [-1.0, 1.0].
        +1.0 means 100% aggressive buying.
        -1.0 means 100% aggressive selling.
        """
        if current_time_ns is None:
            current_time_ns = time.time_ns()

        self.prune_recent_trades(current_time_ns)

        if not self.recent_trades:
            return 0.0

        aggressive_buys = sum(t.qty for t in self.recent_trades if t.is_buyer_aggressor)
        aggressive_sells = sum(t.qty for t in self.recent_trades if not t.is_buyer_aggressor)
        total = aggressive_buys + aggressive_sells

        if total <= 0:
            return 0.0
        return (aggressive_buys - aggressive_sells) / total

    def evaluate_toxicity(
        self, current_time_ns: Optional[int] = None
    ) -> tuple[ToxicityAction, float, float]:
        """
        Evaluates overall flow toxicity and returns recommended quoting action.
        Returns:
            (ToxicityAction, vpin, directional_imbalance)
        """
        if current_time_ns is None:
            current_time_ns = time.time_ns()

        vpin = self.compute_vpin()
        imbalance = self.compute_directional_imbalance(current_time_ns)

        # Extreme general toxicity
        if vpin > 0.85:
            return ToxicityAction.HALT_ALL, vpin, imbalance

        # If VPIN is elevated and there's a strong directional imbalance:
        if vpin >= self.toxicity_threshold or abs(imbalance) >= self.imbalance_halt_threshold:
            if imbalance > 0.4:
                # Heavy aggressive buying -> pulling asks to avoid being run over
                return ToxicityAction.PAUSE_ASKS, vpin, imbalance
            elif imbalance < -0.4:
                # Heavy aggressive selling -> pulling bids to avoid being run over
                return ToxicityAction.PAUSE_BIDS, vpin, imbalance

        return ToxicityAction.ALLOW_BOTH, vpin, imbalance
