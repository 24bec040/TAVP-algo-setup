"""
FIFO Queue Position Tracker.
Models order book queue priority at price levels.
Tracks resting volume ahead of an order, cancellations ahead, and trade consumption.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class QueueOrder:
    order_id: str
    side: str          # "BUY" or "SELL"
    price: float
    qty: float
    queue_ahead: float # Contracts resting ahead of us when placed
    placed_time_ns: int
    filled_qty: float = 0.0

    @property
    def is_filled(self) -> bool:
        return self.filled_qty >= self.qty

    @property
    def remaining_qty(self) -> float:
        return max(0.0, self.qty - self.filled_qty)


class QueueTracker:
    def __init__(self, cancellation_share_factor: float = 0.5):
        """
        cancellation_share_factor: When depth at the level decreases without a trade,
        the fraction of cancellations assumed to occur ahead of our order in the queue.
        Default 0.5 (uniform distribution of cancellations along the queue).
        """
        self.cancellation_share_factor = cancellation_share_factor
        self.active_orders: dict[str, QueueOrder] = {}
        self.last_known_depth_at_price: dict[tuple[str, float], float] = {}

    def place_order(
        self,
        order_id: str,
        side: str,
        price: float,
        qty: float,
        current_book_depth_at_price: float,
        timestamp_ns: int,
    ) -> QueueOrder:
        """
        Place an order at a price level.
        queue_ahead is the existing depth at this price level before our order arrived.
        """
        order = QueueOrder(
            order_id=order_id,
            side=side,
            price=price,
            qty=qty,
            queue_ahead=max(0.0, current_book_depth_at_price),
            placed_time_ns=timestamp_ns,
        )
        self.active_orders[order_id] = order
        key = (side, price)
        self.last_known_depth_at_price[key] = current_book_depth_at_price + qty
        return order

    def cancel_order(self, order_id: str) -> Optional[QueueOrder]:
        return self.active_orders.pop(order_id, None)

    def on_depth_update(
        self, side: str, price: float, new_depth: float, timestamp_ns: int
    ) -> None:
        """
        When total depth at a price decreases without trades, some resting orders were canceled.
        Adjust queue_ahead for orders resting at this price level.
        """
        key = (side, price)
        prev_depth = self.last_known_depth_at_price.get(key, new_depth)
        depth_drop = prev_depth - new_depth

        if depth_drop > 0:
            # Volume was canceled at this level
            for order in self.active_orders.values():
                if order.side == side and abs(order.price - price) < 1e-4:
                    # Cancellations ahead reduce queue_ahead proportionally
                    canceled_ahead = depth_drop * self.cancellation_share_factor
                    order.queue_ahead = max(0.0, order.queue_ahead - canceled_ahead)

        self.last_known_depth_at_price[key] = new_depth

    def on_trade(
        self,
        trade_price: float,
        trade_qty: float,
        is_buyer_maker: bool,
        timestamp_ns: int,
    ) -> list[tuple[QueueOrder, float]]:
        """
        Processes a trade against resting orders:
        - If is_buyer_maker is True: Aggressive seller hit the bid. Bids at or above trade_price get matched.
        - If is_buyer_maker is False: Aggressive buyer lifted the ask. Asks at or below trade_price get matched.
        Returns list of (QueueOrder, filled_qty_this_trade).
        """
        fills: list[tuple[QueueOrder, float]] = []
        target_side = "BUY" if is_buyer_maker else "SELL"

        for order_id, order in list(self.active_orders.items()):
            if order.side != target_side:
                continue

            # Price matching condition
            matches_price = (
                (order.side == "BUY" and order.price >= trade_price - 1e-4)
                or (order.side == "SELL" and order.price <= trade_price + 1e-4)
            )

            if not matches_price:
                continue

            if order.queue_ahead > 0:
                # Trade is absorbed by contracts standing ahead of us
                if trade_qty <= order.queue_ahead:
                    order.queue_ahead -= trade_qty
                    trade_qty = 0.0
                else:
                    consumed_ahead = order.queue_ahead
                    remaining_trade = trade_qty - consumed_ahead
                    order.queue_ahead = 0.0

                    # Remaining trade volume now hits our order
                    fill_amount = min(order.remaining_qty, remaining_trade)
                    order.filled_qty += fill_amount
                    trade_qty -= (consumed_ahead + fill_amount)
                    fills.append((order, fill_amount))
            else:
                # We are at the front of the queue!
                fill_amount = min(order.remaining_qty, trade_qty)
                order.filled_qty += fill_amount
                trade_qty -= fill_amount
                fills.append((order, fill_amount))

            if order.is_filled:
                del self.active_orders[order_id]

            if trade_qty <= 0:
                break

        return fills
