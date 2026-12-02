"""
CLI Script: Run Event-Driven L2 Simulator with Queue Modeling & Adverse Selection Tracking.
Simulates order book matching with exact FIFO queue tracking, maker/taker fee accounting,
and post-fill price displacement analysis.
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import SystemConfig
from src.backtest.simulator import L2MarketMakingSimulator


def generate_test_market_data(num_events: int = 2000, delta_lag_events: int = 6) -> pd.DataFrame:
    """Generates a synchronized sequence of Binance book updates, Delta book updates, and Delta trades."""
    np.random.seed(101)
    base_t_ns = 1700000000 * 1_000_000_000
    events = []

    p_latent = 90000.0

    for i in range(num_events):
        t_ns = base_t_ns + (i * 25_000_000)  # 25ms increments
        p_latent += np.random.normal(0, 0.4)

        # 1. Binance book update (leads)
        b_bid = round(round((p_latent - 0.25) / 0.5) * 0.5, 2)
        b_ask = round(b_bid + 0.50, 2)
        events.append({
            "timestamp_ns": t_ns,
            "event_type": "BINANCE_BOOK",
            "bid_price": b_bid,
            "bid_qty": round(float(np.random.uniform(0.5, 2.0)), 3),
            "ask_price": b_ask,
            "ask_qty": round(float(np.random.uniform(0.5, 2.0)), 3),
            "price": 0.0,
            "qty": 0.0,
            "is_buyer_maker": False,
        })

        # 2. Delta book update (lags by delta_lag_events * 25ms)
        delayed_idx = max(0, i - delta_lag_events)
        d_latent = p_latent if delayed_idx == i else p_latent - np.random.normal(0, 0.2)
        d_bid = round(round((d_latent - 0.50) / 0.5) * 0.5, 2)
        d_ask = round(d_bid + 1.0, 2)  # Wider spread on Delta
        events.append({
            "timestamp_ns": t_ns + 1_000_000,  # +1ms
            "event_type": "DELTA_BOOK",
            "bid_price": d_bid,
            "bid_qty": round(float(np.random.uniform(0.2, 1.0)), 3),
            "ask_price": d_ask,
            "ask_qty": round(float(np.random.uniform(0.2, 1.0)), 3),
            "price": 0.0,
            "qty": 0.0,
            "is_buyer_maker": False,
        })

        # 3. Occasional Delta Trade
        if i % 4 == 0:
            is_sell_aggressor = (np.random.rand() > 0.5)
            trade_price = d_bid if is_sell_aggressor else d_ask
            events.append({
                "timestamp_ns": t_ns + 5_000_000,  # +5ms
                "event_type": "DELTA_TRADE",
                "bid_price": 0.0,
                "bid_qty": 0.0,
                "ask_price": 0.0,
                "ask_qty": 0.0,
                "price": trade_price,
                "qty": round(float(np.random.uniform(0.05, 0.2)), 3),
                "is_buyer_maker": is_sell_aggressor,
            })

    return pd.DataFrame(events)


def main():
    parser = argparse.ArgumentParser(description="L2 Market Making Queue Simulator")
    parser.add_argument("--data-file", help="Path to historical events parquet file (optional)")
    parser.add_argument("--events", type=int, default=3000, help="Number of simulated ticks if generating test data")
    parser.add_argument("--maker-fee-rate", type=float, default=0.0, help="Maker fee rate (e.g. 0.0 for MM tier, 0.0001 for VIP, -0.00005 for rebate)")
    parser.add_argument("--min-margin-bps", type=float, default=0.0, help="Min profit margin in bps over fees (default: 0.0)")

    args = parser.parse_args()

    cfg = SystemConfig()
    cfg.delta.maker_fee_rate = args.maker_fee_rate
    cfg.quoting.min_profit_margin_bps = args.min_margin_bps
    cfg.quoting.base_spread_ticks = 1
    simulator = L2MarketMakingSimulator(cfg)

    if args.data_file and os.path.exists(args.data_file):
        print(f"Loading events from {args.data_file}...")
        df = pd.read_parquet(args.data_file)
    else:
        print(f"Generating {args.events} realistic microstructure events with queue dynamics...")
        df = generate_test_market_data(num_events=args.events)

    print("Running event-driven queue simulator...")
    res = simulator.run(df)

    print("\n" + "=" * 65)
    print("         L2 QUEUE SIMULATION PERFORMANCE REPORT")
    print("=" * 65)
    print(f"Total Trades / Fills:      {res.total_trades}")
    print(f"  Maker Limit Fills:       {res.maker_fills} ({res.maker_fills/max(1, res.total_trades)*100:.1f}%)")
    print(f"  Aggressive Stop Exits:   {res.aggressive_exits}")
    print(f"Total Volume:              {res.total_volume_btc:.4f} BTC")
    print("-" * 65)
    print(f"Gross Spread PnL:          ${res.gross_pnl_usd:+.2f}")
    print(f"Total Fees Paid:           ${res.total_fees_usd:.2f}")
    print(f"Net Realized PnL:          ${res.net_pnl_usd:+.2f}")
    print(f"Net Return on Volume:      {res.net_pnl_bps:+.2f} bps")
    print(f"Annualized Sharpe:         {res.sharpe_ratio:.2f}")
    print(f"Max Drawdown:              ${res.max_drawdown_usd:.2f}")
    print("-" * 65)
    print("Adverse Selection Curve (Post-Fill Mid Price Movement):")
    for horizon, edge in res.adverse_selection_stats.items():
        dir_str = "POSITIVE (Alpha Edge)" if edge > 0 else "NEGATIVE (Adverse Selection)"
        print(f"  {horizon:>18}: {edge:+.2f} bps  [{dir_str}]")
    print("=" * 65 + "\n")


if __name__ == "__main__":
    main()
