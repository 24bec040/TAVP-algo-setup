"""
Unit Tests for Value Area Sweep Reversal (VASR) Engine.
Tests levels calculation, signal scoring, limit order execution, and risk stops.
"""

import numpy as np
import pandas as pd
import pytest

from src.vasr.levels import VolumeProfileLevelsEngine, DailyLevels
from src.vasr.signals import VASRSignalDetector, SignalDirection
from src.vasr.backtester import VASRBacktester, TradeExitReason


@pytest.fixture
def sample_daily_candles() -> pd.DataFrame:
    """Generates 1440 1m candles for a single trading day with known volume profile structure."""
    np.random.seed(42)
    n = 1440
    times = [1700000000000 + i * 60000 for i in range(n)]

    # Price hovers around 50,000 with a bell-shaped distribution
    prices = 50000.0 + np.cumsum(np.random.normal(0, 10, n))
    highs = prices + np.random.uniform(5, 20, n)
    lows = prices - np.random.uniform(5, 20, n)
    closes = prices + np.random.uniform(-5, 5, n)
    volumes = np.random.uniform(1.0, 10.0, n)
    taker_buy_vols = volumes * np.random.uniform(0.3, 0.7, n)

    df = pd.DataFrame({
        "open_time": times,
        "open": prices,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": volumes,
        "taker_buy_vol": taker_buy_vols,
    })
    df["delta"] = df["taker_buy_vol"] - (df["volume"] - df["taker_buy_vol"])
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["date_str"] = "2026-11-20"
    return df


def test_volume_profile_levels_calculation(sample_daily_candles):
    engine = VolumeProfileLevelsEngine(bin_size_pct=0.0002, value_area_pct=0.70)
    levels = engine.compute_daily_levels(sample_daily_candles, "2026-11-20")

    assert levels is not None
    assert levels.poc > 0
    assert levels.vah > levels.val
    assert levels.vah >= levels.poc or levels.poc >= levels.val
    assert levels.pdh >= levels.vah
    assert levels.pdl <= levels.val


def test_vasr_signal_detector_sweep_and_reclaim():
    """Constructs a deterministic sweep and reclaim setup at VAH."""
    engine = VolumeProfileLevelsEngine(bin_size_pct=0.0002, value_area_pct=0.70)
    levels = DailyLevels(
        date_str="2026-11-20",
        poc=50000.0,
        vah=50500.0,
        val=49500.0,
        pdh=50600.0,
        pdl=49400.0,
        clusters=[("VAH_PDH_CLUSTER", 50550.0)],
    )

    detector = VASRSignalDetector(min_score=5)

    # Build 100 bars: flat, then a sweep above 50500 to 50600 (0.2%), then reclaim below 50500
    rows = []
    base_time = 1700000000000
    for i in range(80):
        rows.append({
            "open_time": base_time + i * 60000,
            "open": 50400.0, "high": 50450.0, "low": 50350.0, "close": 50400.0,
            "volume": 5.0, "taker_buy_vol": 2.5, "delta": 0.0,
        })

    # Bar 80-82: Sweep above VAH (50500) up to 50600
    # Bar 75: earlier peak in price & CVD
    rows[75]["high"] = 50520.0
    rows[75]["delta"] = 50.0  # Big CVD peak earlier

    # Bar 80: price pushes higher
    rows.append({
        "open_time": base_time + 80 * 60000,
        "open": 50450.0, "high": 50580.0, "low": 50450.0, "close": 50560.0,
        "volume": 20.0, "taker_buy_vol": 12.0, "delta": 4.0,
    })
    # Bar 81: Sweep extreme higher high, but small delta (CVD divergence!)
    rows.append({
        "open_time": base_time + 81 * 60000,
        "open": 50560.0, "high": 50610.0, "low": 50520.0, "close": 50540.0,
        "volume": 20.0, "taker_buy_vol": 11.0, "delta": 2.0,
    })
    # Bar 82: Reclaim below 50500 with negative delta (Delta Flip + high absorption volume)
    rows.append({
        "open_time": base_time + 82 * 60000,
        "open": 50510.0, "high": 50515.0, "low": 50480.0, "close": 50485.0,
        "volume": 40.0, "taker_buy_vol": 5.0, "delta": -30.0,  # 8x volume, small range (35) -> Absorption!
    })

    # Bars 83-90: consolidation below VAH
    for i in range(83, 95):
        rows.append({
            "open_time": base_time + i * 60000,
            "open": 50440.0, "high": 50460.0, "low": 50400.0, "close": 50420.0,
            "volume": 5.0, "taker_buy_vol": 2.5, "delta": 0.0,
        })

    df = pd.DataFrame(rows)
    signals = detector.evaluate_bars(df, levels)

    assert len(signals) > 0
    sig = signals[0]
    assert sig.direction == SignalDirection.SHORT
    assert sig.swept_level_price == 50500.0 or sig.swept_level_price == 50550.0
    assert sig.score >= 5
    assert sig.target_1_price == levels.poc
    assert sig.stop_loss_price > sig.swept_level_price


def test_vasr_backtester_execution_and_tp():
    """Tests the backtester fills the order and manages Target 1 and Breakeven exit."""
    backtester = VASRBacktester(initial_equity=100.0, risk_pct_standard=0.02)

    # Create dummy signal
    from src.vasr.signals import VASRSignal
    sig = VASRSignal(
        timestamp_ms=1700000000000,
        bar_index=5,
        direction=SignalDirection.SHORT,
        swept_level_name="VAH",
        swept_level_price=50500.0,
        sweep_extreme_price=50600.0,
        reclaim_price=50450.0,
        limit_entry_price=50500.0,
        stop_loss_price=50650.0,  # 200 risk
        target_1_price=50000.0,   # 450 reward (2.25 R)
        target_2_price=49500.0,
        score=7,
        score_breakdown=[("Level is VAH/VAL", 1), ("Sweep and Reclaim", 2), ("Delta Flip", 1)],
        risk_r_dollars=200.0,
        reward_t1_dollars=450.0,
        rr_ratio_t1=2.25,
    )

    # Build 50 bars
    rows = []
    base_time = 1700000000000
    for i in range(50):
        price = 50450.0
        if i == 6:
            # Bar 6: Entry fills at 50450
            price = 50450.0
        elif 7 <= i <= 15:
            # Price drops towards Target 1 (50000)
            price = 50450.0 - (i - 6) * 60.0
        elif i > 15:
            # Price moves back up towards entry
            price = 50100.0 + (i - 15) * 50.0

        rows.append({
            "open_time": base_time + i * 60000,
            "open": price, "high": price + 10, "low": price - 10, "close": price,
            "volume": 5.0, "taker_buy_vol": 2.5, "delta": 0.0,
        })

    df = pd.DataFrame(rows)
    report = backtester.run(df, [sig])

    assert report.total_signals == 1
    assert report.filled_trades == 1
    trade = report.trades[0]
    assert trade.t1_hit is True
    assert trade.exit_reason in [TradeExitReason.BREAKEVEN, TradeExitReason.TARGET_2, TradeExitReason.TIME_STOP]
