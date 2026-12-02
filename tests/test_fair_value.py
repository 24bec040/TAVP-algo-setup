import pytest
import numpy as np

from src.strategy.fair_value import FairValueEngine, BookState


def test_microprice_calculation():
    # Symmetric book
    bs = BookState(bid_price=90000.0, bid_qty=2.0, ask_price=90001.0, ask_qty=2.0, timestamp_ns=1000)
    assert bs.mid_price == 90000.5
    assert bs.microprice == 90000.5

    # Heavy bid side (bid_qty=9, ask_qty=1) -> price should skew toward ask
    bs_heavy_bid = BookState(bid_price=90000.0, bid_qty=9.0, ask_price=90001.0, ask_qty=1.0, timestamp_ns=1000)
    # microprice = (90000 * 1 + 90001 * 9) / 10 = (90000 + 810009) / 10 = 90000.9
    assert abs(bs_heavy_bid.microprice - 90000.9) < 1e-4

    # Heavy ask side (bid_qty=1, ask_qty=9) -> price should skew toward bid
    bs_heavy_ask = BookState(bid_price=90000.0, bid_qty=1.0, ask_price=90001.0, ask_qty=9.0, timestamp_ns=1000)
    assert abs(bs_heavy_ask.microprice - 90000.1) < 1e-4


def test_fair_value_engine_signal():
    engine = FairValueEngine(lookback_window_ms=100, signal_threshold_bps=0.5, weight_binance_lead=0.85)

    t0 = 1_000_000_000
    t1 = t0 + 100_000_000  # +100ms

    # Initial state: both at 90,000
    engine.update_binance(89999.5, 1.0, 90000.5, 1.0, timestamp_ns=t0)
    engine.update_delta(89999.0, 1.0, 90001.0, 1.0, timestamp_ns=t0)

    # Binance moves up to 90,050 at t1; Delta hasn't moved yet
    engine.update_binance(90049.5, 1.0, 90050.5, 1.0, timestamp_ns=t1)
    engine.update_delta(89999.0, 1.0, 90001.0, 1.0, timestamp_ns=t1)

    sig_bps, sig_dollars, fair_price = engine.compute_signal(current_time_ns=t1)

    # Binance moved +50 dollars (+5.55 bps) while Delta moved 0
    assert sig_bps > 5.0
    assert sig_dollars > 45.0
    # Fair price should be pulled up toward Binance
    assert fair_price > engine.delta_state.mid_price
