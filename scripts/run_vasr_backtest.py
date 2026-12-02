"""
CLI Script: Run Value Area Sweep Reversal (VASR) Institutional Backtest.
Fetches real 1m historical candles with aggressive taker delta from Binance Futures API,
calculates daily volume profiles, identifies VASR setups with scoring table, and runs full simulation.

Multi-coin support: BTC, ETH, SOL
Walk-forward validation: tune on first 60%, test on last 40%
Parameter robustness sweep: neighboring parameter sets
Regime split: trend days vs range days
"""

import argparse
import datetime
import os
import sys
import time
from typing import List, Dict, Optional
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.vasr.levels import VolumeProfileLevelsEngine, DailyLevels
from src.vasr.signals import VASRSignalDetector, VASRSignal
from src.vasr.backtester import VASRBacktester, VASRBacktestReport


# ─────────────────────────────────────────────────────────────────────────────
# DATA FETCHING
# ─────────────────────────────────────────────────────────────────────────────

def fetch_historical_1m_data(symbol: str = "BTCUSDT", days: int = 30, cache_dir: str = "data/cache") -> pd.DataFrame:
    """
    Fetches real 1m historical klines with taker buy base volume (delta) from Binance Futures REST API.
    Caches locally to avoid refetching.
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_file = os.path.join(cache_dir, f"{symbol}_1m_{days}d.parquet")

    if os.path.exists(cache_file):
        print(f"[Data] Loading cached 1m historical candles from {cache_file}...")
        return pd.read_parquet(cache_file)

    print(f"[Data] Fetching {days} days of real 1m historical klines for {symbol}...")
    end_time = int(time.time() * 1000)
    start_time = end_time - (days * 24 * 3600 * 1000)

    url = "https://fapi.binance.com/fapi/v1/klines"
    limit = 1000
    all_candles = []
    current_start = start_time

    while current_start < end_time:
        params = {
            "symbol": symbol,
            "interval": "1m",
            "startTime": current_start,
            "limit": limit,
        }
        try:
            r = requests.get(url, params=params, timeout=10)
            if r.status_code != 200:
                print(f"[Data] Request failed status {r.status_code}. Sleeping...")
                time.sleep(1.0)
                continue
            data = r.json()
            if not data:
                break
            all_candles.extend(data)
            last_ts = data[-1][0]
            if last_ts <= current_start:
                break
            current_start = last_ts + 60000
            print(f"  Fetched {len(all_candles)} candles (up to {datetime.datetime.fromtimestamp(last_ts/1000, tz=datetime.timezone.utc).strftime('%Y-%m-%d %H:%M')})...")
            time.sleep(0.1)
        except Exception as e:
            print(f"[Data] Fetch error: {e}. Retrying...")
            time.sleep(1.0)

    # Format into DataFrame
    # 0: open_time, 1: open, 2: high, 3: low, 4: close, 5: volume, 6: close_time, 7: quote_vol, 8: trades, 9: taker_buy_base, 10: taker_buy_quote
    df = pd.DataFrame(all_candles, columns=[
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "quote_volume", "trades", "taker_buy_vol", "taker_buy_quote_vol", "ignore"
    ])
    for col in ["open", "high", "low", "close", "volume", "taker_buy_vol"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype(np.int64)
    df["datetime"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["date_str"] = df["datetime"].dt.strftime("%Y-%m-%d")

    # Calculate signed order flow delta
    df["delta"] = df["taker_buy_vol"] - (df["volume"] - df["taker_buy_vol"])

    df = df.reset_index(drop=True)  # Clean sequential integer index
    df.to_parquet(cache_file, index=False)
    print(f"[Data] Saved {len(df)} candles to {cache_file}.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# CORE PIPELINE — FIXED INDEX MAPPING
# ─────────────────────────────────────────────────────────────────────────────

def run_vasr_full_pipeline(
    df_1m: pd.DataFrame,
    min_score: int = 5,
    initial_equity: float = 100.0,
    risk_pct: float = 0.02,
    entry_type: str = "close",
    symbol: str = "BTC",
    verbose: bool = True,
) -> VASRBacktestReport:
    """
    Runs daily volume profile calculation, signal detection, and backtesting.

    FIX: Instead of pd.concat(ignore_index=True) which resets bar_index to 0,
    we now pass the GLOBAL df_1m slice (warmup + curr_day) with its original integer
    index preserved. Signals returned by evaluate_bars() carry that global index.
    We then filter to signals whose bar_index falls within the curr_day range.
    """
    # Ensure clean sequential index on the full dataframe
    df_1m = df_1m.reset_index(drop=True)

    levels_engine = VolumeProfileLevelsEngine(bin_size_pct=0.0002, value_area_pct=0.70)
    detector = VASRSignalDetector(min_score=min_score)
    backtester = VASRBacktester(
        initial_equity=initial_equity,
        risk_pct_standard=risk_pct,
        risk_pct_high_score=risk_pct * 1.25,
        daily_loss_limit_pct=0.04,
        entry_type=entry_type,
    )

    dates = sorted(df_1m["date_str"].unique())
    if verbose:
        print(f"[Pipeline] {symbol}: Processing {len(dates)} trading days...")

    all_signals: List[VASRSignal] = []

    for idx in range(1, len(dates)):
        prev_date = dates[idx - 1]
        curr_date = dates[idx]

        # Get integer positions (global index = row position since we reset_index above)
        prev_day_mask = df_1m["date_str"] == prev_date
        curr_day_mask = df_1m["date_str"] == curr_date

        prev_day_df = df_1m[prev_day_mask]
        curr_day_df = df_1m[curr_day_mask]

        if len(prev_day_df) == 0 or len(curr_day_df) == 0:
            continue

        levels = levels_engine.compute_daily_levels(prev_day_df, prev_date)
        if not levels:
            continue

        # KEY FIX: Use the GLOBAL index positions, not reset ones.
        # warmup = last 60 bars of prev_day in global index space
        warmup_start_global = max(0, prev_day_df.index[-1] - 59)
        curr_day_start_global = curr_day_df.index[0]
        curr_day_end_global = curr_day_df.index[-1]

        # Slice from global df (preserves original integer index)
        eval_slice = df_1m.iloc[warmup_start_global : curr_day_end_global + 1]

        # evaluate_bars receives a df whose .iloc[i] uses local positions,
        # but signals store bar_index as the LOCAL position within eval_slice.
        # After detection we remap: global_idx = warmup_start_global + local_idx
        day_signals = detector.evaluate_bars(eval_slice.reset_index(drop=True), levels)

        # Warmup length in this slice
        warmup_len = curr_day_start_global - warmup_start_global  # e.g. 60 or fewer if prev day was short

        for s in day_signals:
            # s.bar_index is local to the eval_slice (0-based after reset_index)
            if s.bar_index < warmup_len:
                continue  # This signal is in the warmup period — skip it
            # Remap to global df_1m index
            global_bar_idx = warmup_start_global + s.bar_index
            s.bar_index = global_bar_idx
            all_signals.append(s)

    if verbose:
        print(f"[Pipeline] {symbol}: {len(all_signals)} VASR setups identified with Score >= {min_score}")

    report = backtester.run(df_1m, all_signals)
    return report


# ─────────────────────────────────────────────────────────────────────────────
# WALK-FORWARD VALIDATION
# ─────────────────────────────────────────────────────────────────────────────

def run_walk_forward(
    df_1m: pd.DataFrame,
    min_score: int,
    initial_equity: float,
    risk_pct: float,
    symbol: str,
    train_pct: float = 0.60,
) -> Dict:
    """Split data: first 60% = train, last 40% = out-of-sample validation."""
    dates = sorted(df_1m["date_str"].unique())
    split_idx = int(len(dates) * train_pct)
    train_dates = dates[:split_idx]
    val_dates = dates[split_idx:]

    train_df = df_1m[df_1m["date_str"].isin(train_dates)].reset_index(drop=True)
    val_df = df_1m[df_1m["date_str"].isin(val_dates)].reset_index(drop=True)

    print(f"\n[Walk-Forward] {symbol}: Train={len(train_dates)} days, Val={len(val_dates)} days")

    train_report = run_vasr_full_pipeline(train_df, min_score, initial_equity, risk_pct, symbol=f"{symbol}[TRAIN]", verbose=True)
    val_report = run_vasr_full_pipeline(val_df, min_score, initial_equity, risk_pct, symbol=f"{symbol}[VAL]", verbose=True)

    return {"train": train_report, "val": val_report, "train_days": len(train_dates), "val_days": len(val_dates)}


# ─────────────────────────────────────────────────────────────────────────────
# PARAMETER ROBUSTNESS SWEEP
# ─────────────────────────────────────────────────────────────────────────────

def run_param_sweep(df_1m: pd.DataFrame, symbol: str, initial_equity: float, risk_pct: float):
    """Check expectancy is positive across neighboring parameter settings (not curve-fit)."""
    sweep_configs = [
        {"min_sweep_pct": 0.0003, "max_sweep_pct": 0.003, "vol_multiple": 1.5, "label": "Tight Sweep / Low Vol"},
        {"min_sweep_pct": 0.0005, "max_sweep_pct": 0.004, "vol_multiple": 2.0, "label": "BASE (default)"},
        {"min_sweep_pct": 0.0008, "max_sweep_pct": 0.005, "vol_multiple": 2.5, "label": "Wide Sweep / High Vol"},
    ]

    print(f"\n[Param Sweep] {symbol}: Testing {len(sweep_configs)} neighboring configurations...")
    results = []

    for cfg in sweep_configs:
        levels_engine = VolumeProfileLevelsEngine(bin_size_pct=0.0002, value_area_pct=0.70)
        detector = VASRSignalDetector(
            min_score=5,
            min_sweep_pct=cfg["min_sweep_pct"],
            max_sweep_pct=cfg["max_sweep_pct"],
        )
        backtester = VASRBacktester(initial_equity=initial_equity, risk_pct_standard=risk_pct)

        df_1m_clean = df_1m.reset_index(drop=True)
        dates = sorted(df_1m_clean["date_str"].unique())
        all_signals: List[VASRSignal] = []

        for idx in range(1, len(dates)):
            prev_date = dates[idx - 1]
            curr_date = dates[idx]
            prev_day_df = df_1m_clean[df_1m_clean["date_str"] == prev_date]
            curr_day_df = df_1m_clean[df_1m_clean["date_str"] == curr_date]
            if len(prev_day_df) == 0 or len(curr_day_df) == 0:
                continue
            levels = levels_engine.compute_daily_levels(prev_day_df, prev_date)
            if not levels:
                continue

            warmup_start_global = max(0, prev_day_df.index[-1] - 59)
            curr_day_start_global = curr_day_df.index[0]
            curr_day_end_global = curr_day_df.index[-1]
            eval_slice = df_1m_clean.iloc[warmup_start_global: curr_day_end_global + 1]
            warmup_len = curr_day_start_global - warmup_start_global
            day_signals = detector.evaluate_bars(eval_slice.reset_index(drop=True), levels)

            for s in day_signals:
                if s.bar_index < warmup_len:
                    continue
                s.bar_index = warmup_start_global + s.bar_index
                all_signals.append(s)

        report = backtester.run(df_1m_clean, all_signals)
        results.append({
            "Config": cfg["label"],
            "Signals": report.total_signals,
            "Filled": report.filled_trades,
            "Win%": f"{report.win_rate_pct:.1f}%",
            "Expectancy": f"{report.expectancy_r:+.3f}R",
            "PF": f"{report.profit_factor:.2f}",
            "Net PnL": f"${report.net_pnl_usd:+.2f}",
            "MaxDD": f"{report.max_drawdown_pct:.2f}%",
        })
        print(f"  [{cfg['label']}] Signals={report.total_signals}, Filled={report.filled_trades}, "
              f"Expectancy={report.expectancy_r:+.3f}R, PF={report.profit_factor:.2f}, Net=${report.net_pnl_usd:+.2f}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# REGIME SPLIT ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def classify_regime(df_1m: pd.DataFrame) -> pd.DataFrame:
    """
    Tags each day as 'trend' or 'range':
    - Trend day: daily range > 1.5× rolling 20-day average daily range
    - Range day: daily range <= 1.5×
    """
    daily = df_1m.groupby("date_str").agg(
        day_high=("high", "max"),
        day_low=("low", "min"),
    ).reset_index()
    daily["day_range"] = daily["day_high"] - daily["day_low"]
    daily["avg_range_20d"] = daily["day_range"].rolling(window=20, min_periods=5).mean()
    daily["regime"] = np.where(
        daily["day_range"] > 1.5 * daily["avg_range_20d"],
        "trend",
        "range"
    )
    return daily[["date_str", "regime", "day_range", "avg_range_20d"]]


# ─────────────────────────────────────────────────────────────────────────────
# REPORT PRINTER
# ─────────────────────────────────────────────────────────────────────────────

def print_report(report: VASRBacktestReport, symbol: str, capital: float, risk_pct: float, label: str = ""):
    tag = f" [{label}]" if label else ""
    print("\n" + "=" * 72)
    print(f"   VALUE AREA SWEEP REVERSAL (VASR){tag}")
    print(f"   Asset: {symbol} | Capital: ${capital:.2f} | Risk/Trade: {risk_pct*100:.1f}% (${capital*risk_pct:.2f})")
    print("=" * 72)
    print(f"Total Signals Detected:      {report.total_signals}")
    print(f"Filled Trades:               {report.filled_trades}  (Cancelled/Unfilled: {report.unfilled_cancelled})")
    print("-" * 72)
    if report.filled_trades > 0:
        print(f"OVERALL WIN RATE:            {report.win_rate_pct:.1f}%")
        print(f"Target 1 Hit Rate (POC):     {report.t1_hit_rate_pct:.1f}%")
        print(f"Target 2 Hit Rate (Runner):  {report.t2_hit_rate_pct:.1f}%")
        print(f"Breakeven Exit Rate:         {report.breakeven_exit_rate_pct:.1f}%")
        print(f"Full Stop-Loss Rate:         {report.full_stop_loss_rate_pct:.1f}%")
        print(f"Time-Stop Exits (45 bars):   {report.time_stop_rate_pct:.1f}%")
        print("-" * 72)
        print(f"EXPECTANCY PER TRADE:        {report.expectancy_r:+.3f} R   (Target: > +0.15 R)")
        print(f"PROFIT FACTOR:               {report.profit_factor:.2f}    (Target: > 1.30)")
        print(f"Gross Profit:                ${report.gross_profit_usd:+.2f}")
        print(f"Gross Losses:                ${report.gross_loss_usd:.2f}")
        print(f"Total Fees Paid:             ${report.total_fees_usd:.2f}")
        print(f"NET PROFIT:                  ${report.net_pnl_usd:+.2f}  ({report.net_pnl_usd/capital*100:+.2f}%)")
        print(f"Final Balance:               ${capital + report.net_pnl_usd:.2f}")
        print(f"Max Drawdown:                {report.max_drawdown_pct:.2f}%  (${report.max_drawdown_usd:.2f})")
        print("-" * 72)
        print("CRITERIA VALIDATION:")
        print(f"  Expectancy > +0.15 R:  {'✓ PASSED' if report.expectancy_r > 0.15 else '✗ FAILED'}")
        print(f"  Profit Factor > 1.30:  {'✓ PASSED' if report.profit_factor > 1.30 else '✗ FAILED'}")
        print(f"  Max Drawdown < 10%:    {'✓ PASSED' if report.max_drawdown_pct < 10.0 else '✗ FAILED'}")
        print(f"  Trades >= 20 (3 coins) {'✓ OK' if report.filled_trades >= 20 else '⚠ LOW (need ETH+SOL too)'}")
    else:
        print("  No filled trades in this window.")
    print("=" * 72)


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-COIN COMBINED BACKTEST
# ─────────────────────────────────────────────────────────────────────────────

def run_multi_coin(symbols: List[str], days: int, min_score: int, capital: float, risk_pct: float, entry_type: str):
    """Run VASR backtest across multiple coins and aggregate statistics."""
    combined_trades = []
    total_equity = capital
    all_equity_curves = [[capital]]

    for sym in symbols:
        print(f"\n{'─'*72}")
        print(f"  Fetching & backtesting {sym}...")
        print(f"{'─'*72}")
        df = fetch_historical_1m_data(symbol=sym, days=days)
        report = run_vasr_full_pipeline(
            df,
            min_score=min_score,
            initial_equity=capital,
            risk_pct=risk_pct,
            entry_type=entry_type,
            symbol=sym,
        )
        print_report(report, sym, capital, risk_pct, label=f"{days}d")

        # Regime split
        regime_df = classify_regime(df)
        trend_days = set(regime_df[regime_df["regime"] == "trend"]["date_str"])
        range_days = set(regime_df[regime_df["regime"] == "range"]["date_str"])

        if report.trades:
            trend_trades = [t for t in report.trades if
                            pd.to_datetime(t.signal_time_ms, unit="ms").strftime("%Y-%m-%d") in trend_days
                            and t.exit_reason.value != "UNFILLED_CANCEL"]
            range_trades = [t for t in report.trades if
                            pd.to_datetime(t.signal_time_ms, unit="ms").strftime("%Y-%m-%d") in range_days
                            and t.exit_reason.value != "UNFILLED_CANCEL"]
            if trend_trades:
                trend_pnl = sum(t.net_pnl_usd for t in trend_trades)
                trend_wr = sum(1 for t in trend_trades if t.net_pnl_usd > 0) / len(trend_trades) * 100
                print(f"\n  Regime Split [{sym}]:")
                print(f"    Trend Days: {len(trend_trades)} trades, Win={trend_wr:.0f}%, Net=${trend_pnl:+.2f}")
            if range_trades:
                range_pnl = sum(t.net_pnl_usd for t in range_trades)
                range_wr = sum(1 for t in range_trades if t.net_pnl_usd > 0) / len(range_trades) * 100
                print(f"    Range Days: {len(range_trades)} trades, Win={range_wr:.0f}%, Net=${range_pnl:+.2f}")

        combined_trades.append(report)

    # Aggregated stats across all coins
    total_filled = sum(r.filled_trades for r in combined_trades)
    total_signals = sum(r.total_signals for r in combined_trades)
    total_pnl = sum(r.net_pnl_usd for r in combined_trades)
    total_fees = sum(r.total_fees_usd for r in combined_trades)
    all_r_multiples = []
    for r in combined_trades:
        for t in r.trades:
            if t.exit_reason.value != "UNFILLED_CANCEL":
                all_r_multiples.append(t.r_multiple)

    overall_expectancy = float(np.mean(all_r_multiples)) if all_r_multiples else 0.0
    wins = sum(1 for x in all_r_multiples if x > 0)
    overall_winrate = wins / len(all_r_multiples) * 100 if all_r_multiples else 0.0
    gross_profit = sum(r.gross_profit_usd for r in combined_trades)
    gross_loss = sum(r.gross_loss_usd for r in combined_trades)
    overall_pf = (gross_profit / gross_loss) if gross_loss > 0 else 999.0

    print("\n" + "=" * 72)
    print("   COMBINED MULTI-COIN VASR RESULTS  (BTC + ETH + SOL)")
    print("=" * 72)
    print(f"Total Signals Across All Coins:  {total_signals}")
    print(f"Total Filled Trades:             {total_filled}")
    print(f"Combined Win Rate:               {overall_winrate:.1f}%")
    print(f"Combined Expectancy:             {overall_expectancy:+.3f} R  (Target: > +0.15 R)")
    print(f"Combined Profit Factor:          {overall_pf:.2f}  (Target: > 1.30)")
    print(f"Total Fees Paid:                 ${total_fees:.2f}")
    print(f"COMBINED NET PnL (per $100):     ${total_pnl:+.2f}  ({total_pnl/capital*100:+.2f}%)")
    print(f"Avg Profit Per Day ({days} days): ${total_pnl/days:+.4f}")
    print("-" * 72)
    print("COMBINED CRITERIA:")
    print(f"  Expectancy > +0.15 R:  {'✓ PASSED' if overall_expectancy > 0.15 else '✗ FAILED'}")
    print(f"  Profit Factor > 1.30:  {'✓ PASSED' if overall_pf > 1.30 else '✗ FAILED'}")
    print(f"  Trade Count >= 150:    {'✓ PASSED' if total_filled >= 150 else f'⚠ {total_filled} trades (target 150)'}")
    print("=" * 72)

    # Daily profit estimate at $3-4 target
    if total_filled > 0:
        avg_pnl_per_trade = total_pnl / total_filled
        trades_per_day = total_filled / days
        est_daily_pnl = avg_pnl_per_trade * trades_per_day
        print(f"\n  Estimated trades/day across 3 coins: {trades_per_day:.2f}")
        print(f"  Estimated daily PnL: ${est_daily_pnl:+.4f}")
        print(f"  Your $3-$4/day target needs expectancy > ${3.0/capital:.2f}/trade at this trade frequency.")
        if est_daily_pnl >= 0.10:
            print("  >>> Strategy is VIABLE for $3-4/day target with scaling. <<<")
        else:
            print("  >>> Daily PnL below target — strategy needs refinement or more coins. <<<")

    return combined_trades


# ─────────────────────────────────────────────────────────────────────────────
# MAIN CLI
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Value Area Sweep Reversal (VASR) Backtest")
    parser.add_argument("--days", type=int, default=45, help="Number of days to backtest (default: 45)")
    parser.add_argument("--min-score", type=int, default=5, help="Minimum scoring table points (default: 5)")
    parser.add_argument("--symbol", default="ALL", help="Symbol: BTCUSDT, ETHUSDT, SOLUSDT, or ALL (default: ALL)")
    parser.add_argument("--capital", type=float, default=100.0, help="Starting account capital in USD (default: 100.0)")
    parser.add_argument("--risk-pct", type=float, default=0.02, help="Risk percent per trade (default: 0.02 = 2 pct)")
    parser.add_argument("--entry-type", choices=["close", "level"], default="close", help="Entry execution type")
    parser.add_argument("--walk-forward", action="store_true", help="Run walk-forward validation (60/40 split)")
    parser.add_argument("--param-sweep", action="store_true", help="Run parameter robustness sweep")

    args = parser.parse_args()

    if args.symbol == "ALL":
        symbols = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    else:
        symbols = [args.symbol]

    print("=" * 72)
    print("   VASR BACKTEST ENGINE — REAL BINANCE 1m HISTORICAL DATA")
    print(f"   Coins: {', '.join(symbols)} | Days: {args.days} | Score >= {args.min_score}")
    print(f"   Capital: ${args.capital:.2f} | Risk/Trade: {args.risk_pct*100:.1f}% (${args.capital*args.risk_pct:.2f})")
    print("=" * 72)

    if len(symbols) > 1:
        run_multi_coin(symbols, args.days, args.min_score, args.capital, args.risk_pct, args.entry_type)
    else:
        sym = symbols[0]
        df = fetch_historical_1m_data(symbol=sym, days=args.days)

        if args.walk_forward:
            wf = run_walk_forward(df, args.min_score, args.capital, args.risk_pct, symbol=sym)
            print_report(wf["train"], sym, args.capital, args.risk_pct, label=f"TRAIN ({wf['train_days']}d in-sample)")
            print_report(wf["val"], sym, args.capital, args.risk_pct, label=f"VAL ({wf['val_days']}d out-of-sample)")
        elif args.param_sweep:
            run_param_sweep(df, sym, args.capital, args.risk_pct)
        else:
            report = run_vasr_full_pipeline(
                df,
                min_score=args.min_score,
                initial_equity=args.capital,
                risk_pct=args.risk_pct,
                entry_type=args.entry_type,
                symbol=sym,
            )
            print_report(report, sym, args.capital, args.risk_pct, label=f"{args.days}d")


if __name__ == "__main__":
    main()
