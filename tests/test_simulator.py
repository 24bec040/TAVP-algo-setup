import pytest
import numpy as np
import pandas as pd

from config.settings import SystemConfig
from src.backtest.simulator import L2MarketMakingSimulator
from scripts.run_simulation import generate_test_market_data


def test_simulator_end_to_end():
    cfg = SystemConfig()
    # Configure for market maker tier / tight quoting test
    cfg.delta.maker_fee_rate = 0.0
    cfg.quoting.min_profit_margin_bps = 0.0
    cfg.quoting.base_spread_ticks = 1

    simulator = L2MarketMakingSimulator(cfg)
    events_df = generate_test_market_data(num_events=500)
    result = simulator.run(events_df)

    assert result.total_trades > 0
    assert result.total_volume_btc > 0
    assert len(result.fills) == result.total_trades
    assert "edge_500ms_bps" in result.adverse_selection_stats
    assert len(result.pnl_curve) > 0
