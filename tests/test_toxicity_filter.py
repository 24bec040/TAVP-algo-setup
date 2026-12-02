import pytest
from src.strategy.toxicity_filter import ToxicityFilter, ToxicityAction


def test_toxicity_filter_balanced():
    # 5 BTC per bucket
    filt = ToxicityFilter(bucket_volume=5.0, num_buckets=5, toxicity_threshold=0.65)

    # Feed balanced buy/sell flow
    t_ns = 1_000_000_000
    for _ in range(5):
        filt.on_trade(price=90000.0, qty=2.5, is_buyer_maker=True, timestamp_ns=t_ns)   # Sell
        filt.on_trade(price=90000.0, qty=2.5, is_buyer_maker=False, timestamp_ns=t_ns)  # Buy
        t_ns += 10_000_000

    action, vpin, imb = filt.evaluate_toxicity(current_time_ns=t_ns)
    assert vpin < 0.2
    assert action == ToxicityAction.ALLOW_BOTH


def test_toxicity_filter_toxic_buying():
    filt = ToxicityFilter(bucket_volume=5.0, num_buckets=5, toxicity_threshold=0.60)

    t_ns = 1_000_000_000
    # Feed 100% aggressive buying
    for _ in range(10):
        filt.on_trade(price=90000.0, qty=3.0, is_buyer_maker=False, timestamp_ns=t_ns)
        t_ns += 10_000_000

    action, vpin, imb = filt.evaluate_toxicity(current_time_ns=t_ns)
    assert vpin > 0.8
    assert imb > 0.8
    # When aggressive buyers dominate, asks must be paused to prevent adverse fills
    assert action in (ToxicityAction.PAUSE_ASKS, ToxicityAction.HALT_ALL)


def test_toxicity_filter_toxic_selling():
    filt = ToxicityFilter(bucket_volume=5.0, num_buckets=5, toxicity_threshold=0.60)

    t_ns = 1_000_000_000
    # Feed 100% aggressive selling
    for _ in range(10):
        filt.on_trade(price=90000.0, qty=3.0, is_buyer_maker=True, timestamp_ns=t_ns)
        t_ns += 10_000_000

    action, vpin, imb = filt.evaluate_toxicity(current_time_ns=t_ns)
    assert vpin > 0.8
    assert imb < -0.8
    # When aggressive sellers dominate, bids must be paused
    assert action in (ToxicityAction.PAUSE_BIDS, ToxicityAction.HALT_ALL)
