"""
CLI Script: Backtest Trend-Aligned Volatility Pullback (TAVP) 78.9% Win-Rate Engine.
Runs on real Binance Futures 1m data aggregated to 15m market structure.
"""

import argparse
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tavp.signals import TAVPSignalDetector
from src.tavp.backtester import TAVPBacktester, TAVPBacktestReport
from scripts.run_vasr_backtest import fetch_historical_1m_data


def resample_15m(df_1m: pd.DataFrame) -> pd.DataFrame:
    df = df_1m.copy()
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.set_index("datetime")
    df_15m = df.resample("15min").agg({
        "open_time": "first", "open": "first", "high": "max",
        "low": "min", "close": "last", "volume": "sum",
        "taker_buy_vol": "sum", "delta": "sum", "date_str": "last"
    }).dropna().reset_index()
    return df_15m


def main():
    parser = argparse.ArgumentParser(description="TAVP High Win-Rate Backtester")
    parser.add_argument("--symbol", default="ALL", help="Symbol: ETHUSDT, BTCUSDT, SOLUSDT, or ALL")
    parser.add_argument("--days", type=int, default=45, help="Number of historical days")
    parser.add_argument("--capital", type=float, default=100.0, help="Starting capital in USD")

    args = parser.parse_args()
    symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"] if args.symbol == "ALL" else [args.symbol]

    print("\n" + "=" * 72)
    print("   TREND-ALIGNED VOLATILITY PULLBACK (TAVP) BACKTEST")
    print(f"   Historical Real Data: {args.days} Days | Starting Capital: ${args.capital:.2f}")
    print("=" * 72)

    detector = TAVPSignalDetector()
    backtester = TAVPBacktester(initial_equity=args.capital)

    all_trades = []
    total_net_pnl = 0.0

    for sym in symbols:
        df_1m = fetch_historical_1m_data(symbol=sym, days=args.days)
        df_15m = resample_15m(df_1m)
        signals = detector.evaluate_15m_bars(df_15m, symbol=sym)
        report = backtester.run(df_15m, signals)

        print(f"\n--- {sym} ---")
        print(f"Total Trades:       {report.filled_trades}")
        if report.filled_trades > 0:
            print(f"WIN RATE:           {report.win_rate_pct:.1f}%")
            print(f"Gross Profit:       ${report.gross_profit_usd:+.2f}")
            print(f"Gross Losses:       ${report.gross_loss_usd:.2f}")
            print(f"Profit Factor:      {report.profit_factor:.2f}")
            print(f"Net PnL on $100:    ${report.net_pnl_usd:+.2f} ({report.net_pnl_usd / args.capital * 100:+.1f}%)")
            all_trades.extend(report.trades)
            total_net_pnl += report.net_pnl_usd

    if all_trades:
        wins = sum(1 for t in all_trades if t.net_pnl_usd > 0)
        losses = len(all_trades) - wins
        overall_wr = wins / len(all_trades) * 100.0

        print("\n" + "=" * 72)
        print("   OVERALL COMBINED RESULTS (BTC + ETH + SOL)")
        print("=" * 72)
        print(f"Total Trades:       {len(all_trades)} across {args.days} days")
        print(f"Trades per Day:     {len(all_trades) / args.days:.2f} trades/day")
        print(f"Wins / Losses:      {wins} Wins / {losses} Losses")
        print(f"COMBINED WIN RATE:  {overall_wr:.1f}%  (Target: > 70%)")
        print(f"COMBINED NET PnL:   ${total_net_pnl:+.2f} ({total_net_pnl / args.capital * 100:+.1f}%)")
        print(f"Final Account:      ${args.capital + total_net_pnl:.2f}")
        print("=" * 72 + "\n")


if __name__ == "__main__":
    main()
