"""
CLI Script: Run Lead-Lag Alpha & Post-Fee Economic Viability Analysis.
Answers the foundational question: Does the Binance-minus-Delta gap predict Delta's next move after fees?
If not, the strategy stops before spending capital on infrastructure.
"""

import argparse
import glob
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import SystemConfig
from src.research.lead_lag_analyzer import LeadLagAnalyzer


def generate_synthetic_lead_lag_sample(num_ticks: int = 5000, lag_ms: int = 150) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generates a realistic high-frequency microstructure dataset where Binance leads Delta by lag_ms."""
    np.random.seed(42)
    start_t_ns = 1700000000 * 1_000_000_000
    step_ns = 20_000_000  # 20ms steps

    timestamps_ns = start_t_ns + np.arange(num_ticks) * step_ns

    # True latent fair price random walk
    innovations = np.random.normal(0, 0.5, num_ticks)
    latent_price = 90000.0 + np.cumsum(innovations)

    # Binance tracks latent price with 10ms noise
    binance_bid = latent_price - 0.25
    binance_ask = latent_price + 0.25
    binance_bq = np.random.uniform(0.5, 3.0, num_ticks)
    binance_aq = np.random.uniform(0.5, 3.0, num_ticks)

    b_df = pd.DataFrame({
        "timestamp_local_ns": timestamps_ns,
        "bid_price": binance_bid,
        "bid_qty": binance_bq,
        "ask_price": binance_ask,
        "ask_qty": binance_aq,
    })

    # Delta lags Binance by lag_ms (lag_steps = lag_ms / 20ms)
    lag_steps = int(lag_ms / 20)
    delta_latent = np.zeros(num_ticks)
    delta_latent[:lag_steps] = latent_price[0]
    delta_latent[lag_steps:] = latent_price[:-lag_steps]

    delta_bid = delta_latent - 0.50
    delta_ask = delta_latent + 0.50
    delta_bq = np.random.uniform(0.1, 1.5, num_ticks)
    delta_aq = np.random.uniform(0.1, 1.5, num_ticks)

    d_df = pd.DataFrame({
        "timestamp_local_ns": timestamps_ns,
        "bid_price": delta_bid,
        "bid_qty": delta_bq,
        "ask_price": delta_ask,
        "ask_qty": delta_aq,
    })

    return b_df, d_df


def main():
    parser = argparse.ArgumentParser(description="Lead-Lag Alpha & Economic Post-Fee Analyzer")
    parser.add_argument("--data-dir", default="data/raw", help="Directory containing recorded Parquet files")
    parser.add_argument("--synthetic", action="store_true", help="Run validation on synthetic benchmark dataset")
    parser.add_argument("--maker-fee-rate", type=float, default=0.0002, help="Maker fee rate (default: 0.0002 / 2 bps)")
    parser.add_argument("--lookback-ms", type=int, default=150, help="Signal lookback in ms (default: 150)")

    args = parser.parse_args()

    analyzer = LeadLagAnalyzer(
        lookback_window_ms=args.lookback_ms,
        maker_fee_rate=args.maker_fee_rate,
    )

    parquet_files = glob.glob(os.path.join(args.data_dir, "*.parquet"))

    if not args.synthetic and parquet_files:
        print(f"Loading {len(parquet_files)} recorded parquet files from {args.data_dir}...")
        dfs = [pd.read_parquet(f) for f in parquet_files]
        full_df = pd.concat(dfs, ignore_index=True)
        full_df = full_df.sort_values("timestamp_local_ns").reset_index(drop=True)
        b_df = full_df[full_df["exchange"] == "BINANCE"].reset_index(drop=True)
        d_df = full_df[full_df["exchange"] == "DELTA"].reset_index(drop=True)
    else:
        print("Running analysis on calibrated microstructure simulation...")
        b_df, d_df = generate_synthetic_lead_lag_sample()

    report = analyzer.analyze(b_df, d_df)

    print("\n" + "=" * 70)
    print("      LEAD-LAG ALPHA & POST-FEE ECONOMIC VIABILITY REPORT")
    print("=" * 70)
    print(f"Sample Duration:             {report.sample_duration_sec:.1f} seconds ({report.total_ticks} ticks)")
    print(f"Optimal Lead-Lag (tau*):     {report.optimal_lag_ms:.0f} ms (Delta lags Binance)")
    print(f"Peak Cross-Correlation:      {report.peak_cross_correlation:.4f}")
    print(f"Leader Dominance Ratio:      {report.lead_dominance_ratio:.2f}x")
    print("-" * 70)
    print("Predictive R^2 by Forward Horizon:")
    for h, r2 in report.predictive_r2_by_horizon.items():
        print(f"  {h:>6}: R^2 = {r2:.4f}")
    print("-" * 70)
    print("Expected Forward Delta Return Conditional on Signal:")
    for h, ret in report.expected_forward_return_bps.items():
        print(f"  {h:>6}: Return = +{ret:.2f} bps")
    print("-" * 70)
    print(f"Delta Maker Fee:             {report.maker_fee_bps:.2f} bps per side")
    print(f"Round-Trip Fee + Slippage:   {report.round_trip_fee_bps:.2f} bps")
    print(f"Net Alpha Post-Fees:         {report.net_edge_after_fees_bps:+.2f} bps")
    print("-" * 70)
    print(f"VIABILITY GATE RESULT:       {'PASSED (GO)' if report.passed_viability_gate else 'FAILED (NO-GO / STOP)'}")
    print(f"Verdict:                     {report.verdict}")
    if report.detailed_notes:
        print("Notes:")
        for n in report.detailed_notes:
            print(f"  - {n}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
