import pytest
from src.backtest.queue_tracker import QueueTracker


def test_queue_tracker_priority_and_fill():
    qt = QueueTracker()

    # Place buy limit order at 90000.0 for 0.1 BTC when book already has 0.5 BTC resting
    qt.place_order(
        order_id="ORD_1",
        side="BUY",
        price=90000.0,
        qty=0.1,
        current_book_depth_at_price=0.5,
        timestamp_ns=1000,
    )

    # Trade 1: Aggressive seller sells 0.3 BTC at 90000.0
    # Should absorb 0.3 BTC from queue ahead; our order does NOT fill yet
    fills1 = qt.on_trade(trade_price=90000.0, trade_qty=0.3, is_buyer_maker=True, timestamp_ns=2000)
    assert len(fills1) == 0
    assert abs(qt.active_orders["ORD_1"].queue_ahead - 0.2) < 1e-4

    # Trade 2: Another aggressive sell of 0.25 BTC
    # Consumes remaining 0.2 BTC ahead and fills 0.05 BTC of our order
    fills2 = qt.on_trade(trade_price=90000.0, trade_qty=0.25, is_buyer_maker=True, timestamp_ns=3000)
    assert len(fills2) == 1
    assert fills2[0][0].order_id == "ORD_1"
    assert abs(fills2[0][1] - 0.05) < 1e-4
    assert qt.active_orders["ORD_1"].queue_ahead == 0.0
    assert abs(qt.active_orders["ORD_1"].remaining_qty - 0.05) < 1e-4

    # Trade 3: Further sell of 0.1 BTC completes our order
    fills3 = qt.on_trade(trade_price=90000.0, trade_qty=0.1, is_buyer_maker=True, timestamp_ns=4000)
    assert len(fills3) == 1
    assert abs(fills3[0][1] - 0.05) < 1e-4
    assert "ORD_1" not in qt.active_orders  # Removed after full fill


def test_queue_tracker_cancellations_ahead():
    qt = QueueTracker(cancellation_share_factor=0.5)

    # 1.0 BTC depth initially resting ahead of us
    qt.place_order("ORD_2", "BUY", 90000.0, 0.1, current_book_depth_at_price=1.0, timestamp_ns=1000)

    # Total depth drops from 1.1 to 0.5 without a trade (0.6 BTC canceled)
    # With 0.5 cancellation_share_factor, 0.3 BTC of cancellations assumed ahead of us
    qt.on_depth_update(side="BUY", price=90000.0, new_depth=0.5, timestamp_ns=2000)
    assert abs(qt.active_orders["ORD_2"].queue_ahead - 0.7) < 1e-4
