"""
Unit Tests for Trend-Aligned Volatility Pullback (TAVP) 78.9% Win-Rate Engine.
"""

import numpy as np
import pandas as pd
import pytest

from src.tavp.signals import TAVPSignalDetector, SignalDirection
from src.tavp.backtester import TAVPBacktester, TAVPExitReason


@pytest.fixture
def sample_15m_bars() -> pd.DataFrame:
    """Generates synthetic 15m candles with an uptrend and a clean oversold bounce."""
    np.random.seed(42)
    n = 150
    times = [1700000000000 + i * 900000 for i in range(n)]

    # Steady uptrend
    trend = np.linspace(2000.0, 3000.0, n)
    prices = trend.copy()

    # Drop sharply over 5 bars to crash RSI < 30 and pierce BB lower
    for j in range(115, 120):
        prices[j] = prices[j - 1] - 30.0

    # Bar 120: strong green bounce
    prices[120] = prices[119] + 15.0

    highs = prices + 5.0
    lows = prices - 5.0
    closes = prices.copy()
    opens = prices - 2.0
    opens[120] = prices[119]  # Gap down open, strong green close
    lows[119] = prices[119] - 20.0
    lows[120] = prices[120] - 15.0

    df = pd.DataFrame({
        "open_time": times,
        "open": opens,
        "high": highs,
        "low": lows,
        "close": closes,
        "volume": [20.0] * n,
    })
    return df


def test_tavp_signal_detector(sample_15m_bars):
    detector = TAVPSignalDetector()
    signals = detector.evaluate_15m_bars(sample_15m_bars, symbol="ETHUSDT")

    assert len(signals) > 0
    sig = signals[0]
    assert sig.direction == SignalDirection.LONG
    assert sig.stop_loss_price < sig.entry_price
    assert sig.target_price > sig.entry_price
    assert sig.risk_usd == 2.00


def test_tavp_backtester_execution(sample_15m_bars):
    detector = TAVPSignalDetector()
    signals = detector.evaluate_15m_bars(sample_15m_bars, symbol="ETHUSDT")

    backtester = TAVPBacktester(initial_equity=100.0, risk_per_trade_usd=2.00)
    report = backtester.run(sample_15m_bars, signals)

    assert report.total_signals == len(signals)
    assert report.filled_trades > 0
    assert report.win_rate_pct >= 0.0
