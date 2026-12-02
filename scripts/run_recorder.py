"""
CLI Script: Run Dual-Feed Recorder.
Captures synchronized Binance Futures and Delta Exchange ticks.
"""

import argparse
import asyncio
import os
import sys

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import BinanceConfig, DeltaConfig
from src.recorder.dual_recorder import DualFeedRecorder


def main():
    parser = argparse.ArgumentParser(description="Dual-Feed Order Book & Trade Recorder")
    parser.add_argument("--binance-symbol", default="BTCUSDT", help="Binance symbol (default: BTCUSDT)")
    parser.add_argument("--delta-symbol", default="BTCUSDT", help="Delta symbol (default: BTCUSDT)")
    parser.add_argument("--use-india", action="store_true", help="Use Delta India endpoints")
    parser.add_argument("--duration-sec", type=float, default=60.0, help="Duration to record in seconds (default: 60)")
    parser.add_argument("--output-dir", default="data/raw", help="Output directory")

    args = parser.parse_args()

    b_cfg = BinanceConfig(symbol=args.binance_symbol)
    d_cfg = DeltaConfig(symbol=args.delta_symbol, use_india=args.use_india)

    recorder = DualFeedRecorder(
        binance_config=b_cfg,
        delta_config=d_cfg,
        output_dir=args.output_dir,
    )

    print(f"Starting dual recorder for {args.duration_sec}s...")
    asyncio.run(recorder.start(duration_sec=args.duration_sec))


if __name__ == "__main__":
    main()
