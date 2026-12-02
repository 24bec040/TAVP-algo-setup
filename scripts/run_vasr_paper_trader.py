"""
CLI Script: Live Real-Time Paper Trader for Value Area Sweep Reversal (VASR).
Streams live 1m candles and aggressor order flow from Binance Futures,
recomputes Daily Volume Profiles (VAH/VAL/POC/PDH/PDL) at 00:00 UTC,
detects institutional sweeps and reclaims with real-time scoring,
and executes simulated limit orders with 2-stage exits and risk protection.
"""

import argparse
import asyncio
import datetime
import os
import sys
import time
from typing import Dict, List, Optional
import numpy as np
import pandas as pd
import aiohttp
import orjson

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.vasr.levels import VolumeProfileLevelsEngine, DailyLevels
from src.vasr.signals import VASRSignalDetector, VASRSignal, SignalDirection
from src.vasr.backtester import TradeExitReason
from src.notifier.telegram import TelegramNotifier
from src.news.news_filter import NewsFilter
from scripts.run_vasr_backtest import fetch_historical_1m_data


class ActivePaperPosition:
    def __init__(
        self,
        symbol: str,
        signal: VASRSignal,
        entry_price: float,
        position_size: float,
        risk_usd: float,
        entry_time: float,
        entry_bar: int,
    ):
        self.symbol = symbol
        self.signal = signal
        self.direction = signal.direction
        self.entry_price = entry_price
        self.active_stop = signal.stop_loss_price
        self.target_1 = signal.target_1_price
        self.target_2 = signal.target_2_price
        self.position_size = position_size
        self.remaining_size = position_size
        self.risk_usd = risk_usd
        self.entry_time = entry_time
        self.entry_bar = entry_bar
        self.t1_hit = False
        self.t2_hit = False
        self.realized_pnl = 0.0
        self.fees_paid = 0.0
        self.bars_held = 0


class VASRPaperTrader:
    def __init__(
        self,
        symbols: List[str],
        capital: float = 100.0,
        risk_pct: float = 0.02,
        min_score: int = 5,
        time_stop_bars: int = 45,
    ):
        self.symbols = symbols
        self.capital = capital
        self.equity = capital
        self.risk_pct = risk_pct
        self.min_score = min_score
        self.time_stop_bars = time_stop_bars
        self.daily_loss_limit_pct = 0.04
        self.daily_pnl = 0.0
        self.daily_stopped = False
        self.current_day_str = ""

        # Performance tracking
        self.total_signals = 0
        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_pnl = 0.0
        self.total_fees = 0.0

        # Engines
        self.levels_engine = VolumeProfileLevelsEngine(bin_size_pct=0.0002, value_area_pct=0.70)
        self.detector = VASRSignalDetector(min_score=min_score)
        self.notifier = TelegramNotifier()
        self.news_filter = NewsFilter(freeze_duration_minutes=30)

        # State per symbol: candles DataFrame, DailyLevels, active position
        self.candle_buffers: Dict[str, pd.DataFrame] = {}
        self.active_levels: Dict[str, Optional[DailyLevels]] = {s: None for s in symbols}
        self.open_positions: Dict[str, Optional[ActivePaperPosition]] = {s: None for s in symbols}
        self.pending_orders: Dict[str, Optional[Dict]] = {s: None for s in symbols}

        self.is_running = False

    async def initialize(self) -> None:
        """Prefetches historical candles and calculates initial levels for each coin."""
        print("\n" + "=" * 70)
        print("   INITIALIZING VASR LIVE SCANNER & PAPER TRADER")
        print("=" * 70)
        print(f"Active Symbols:  {', '.join(self.symbols)}")
        print(f"Account Capital: ${self.capital:.2f} | Risk/Trade: {self.risk_pct*100:.1f}% (${self.capital*self.risk_pct:.2f})")
        print(f"Daily Loss Cap:  {self.daily_loss_limit_pct*100:.1f}% (${self.capital*self.daily_loss_limit_pct:.2f})")
        print(f"Min Score:       {self.min_score} pts | Time Stop: {self.time_stop_bars} bars")
        print("=" * 70 + "\n")

        for sym in self.symbols:
            print(f"[Init] Fetching recent market history for {sym}...")
            df = fetch_historical_1m_data(symbol=sym, days=3)
            self.candle_buffers[sym] = df.tail(300).copy().reset_index(drop=True)

            # Compute initial levels from yesterday
            dates = sorted(df["date_str"].unique())
            if len(dates) >= 2:
                prev_date = dates[-2]
                prev_day_df = df[df["date_str"] == prev_date]
                levels = self.levels_engine.compute_daily_levels(prev_day_df, prev_date)
                self.active_levels[sym] = levels
                if levels:
                    print(f"  [{sym}] Daily Levels Loaded for {prev_date}:")
                    print(f"    POC: ${levels.poc:.2f} | VAH: ${levels.vah:.2f} | VAL: ${levels.val:.2f} | PDH: ${levels.pdh:.2f} | PDL: ${levels.pdl:.2f}")

    async def start(self, duration_sec: Optional[float] = None) -> None:
        await self.initialize()
        self.is_running = True

        # Send immediate startup notification to Telegram
        await self.notifier.notify_bot_started(self.symbols, self.capital, self.risk_pct)

        stream_task = asyncio.create_task(self._run_binance_kline_stream())
        dash_task = asyncio.create_task(self._dashboard_loop())
        news_task = asyncio.create_task(self._news_monitor_loop())
        tasks = [stream_task, dash_task, news_task]

        if duration_sec:
            async def auto_stop():
                await asyncio.sleep(duration_sec)
                self.is_running = False
                stream_task.cancel()
                dash_task.cancel()
                news_task.cancel()
            tasks.append(asyncio.create_task(auto_stop()))

        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.is_running = False
            self._print_final_summary()

    async def _run_binance_kline_stream(self) -> None:
        """Connects to Binance combined kline stream for all tracked symbols."""
        streams = [f"{sym.lower()}@kline_1m" for sym in self.symbols]
        ws_url = f"wss://fstream.binance.com/stream?streams={'/'.join(streams)}"

        while self.is_running:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(ws_url) as ws:
                        print(f"[Stream] Connected to Binance Kline Stream: {', '.join(self.symbols)}")
                        async for msg in ws:
                            if not self.is_running:
                                break
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                data = orjson.loads(msg.data)
                                stream_name = data.get("stream", "")
                                payload = data.get("data", {})
                                if "@kline_1m" in stream_name and "k" in payload:
                                    self._on_kline(payload["k"])
            except Exception as e:
                print(f"[Stream] WebSocket reconnecting: {e}")
                await asyncio.sleep(2.0)

    def _on_kline(self, k: dict) -> None:
        """Handles incoming 1m candle updates."""
        symbol = k["s"]
        if symbol not in self.candle_buffers:
            return

        is_closed = k.get("x", False)
        t_ms = int(k["t"])
        o = float(k["o"])
        h = float(k["h"])
        l = float(k["l"])
        c = float(k["c"])
        v = float(k["v"])
        tbv = float(k.get("V", v * 0.5))  # taker buy base volume
        delta = tbv - (v - tbv)

        bar_date = datetime.datetime.fromtimestamp(t_ms / 1000, tz=datetime.timezone.utc).strftime("%Y-%m-%d")

        # Daily reset check at 00:00 UTC
        if bar_date != self.current_day_str:
            self.current_day_str = bar_date
            self.daily_pnl = 0.0
            self.daily_stopped = False
            self._recalculate_daily_levels(symbol, bar_date)

        # Update active position price checks
        pos = self.open_positions.get(symbol)
        if pos:
            self._update_position(pos, h, l, c, t_ms)

        # Update pending orders
        pending = self.pending_orders.get(symbol)
        if pending:
            self._check_pending_fill(symbol, pending, h, l, c, t_ms)

        # If bar is finalized (closed), append to buffer and evaluate signals
        if is_closed:
            df = self.candle_buffers[symbol]
            new_row = pd.DataFrame([{
                "open_time": t_ms,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v,
                "taker_buy_vol": tbv,
                "delta": delta,
                "datetime": pd.to_datetime(t_ms, unit="ms", utc=True),
                "date_str": bar_date,
            }])
            df = pd.concat([df, new_row], ignore_index=True).tail(300).reset_index(drop=True)
            self.candle_buffers[symbol] = df

            # Scan for VASR setups
            levels = self.active_levels.get(symbol)
            if levels and not self.open_positions.get(symbol) and not self.pending_orders.get(symbol):
                self._scan_for_signals(symbol, df, levels)

    def _recalculate_daily_levels(self, symbol: str, current_date_str: str) -> None:
        """Recalculates volume profile levels from the completed day."""
        df = self.candle_buffers.get(symbol)
        if df is None or len(df) < 60:
            return
        dates = sorted(df["date_str"].unique())
        if len(dates) >= 2:
            prev_date = dates[-2]
            prev_df = df[df["date_str"] == prev_date]
            levels = self.levels_engine.compute_daily_levels(prev_df, prev_date)
            if levels:
                self.active_levels[symbol] = levels
                print(f"\n[Levels Roll] {symbol} New Daily Levels for {prev_date}:")
                print(f"  POC: ${levels.poc:.2f} | VAH: ${levels.vah:.2f} | VAL: ${levels.val:.2f}\n")

    def _scan_for_signals(self, symbol: str, df: pd.DataFrame, levels: DailyLevels) -> None:
        """Evaluates latest closed bars for institutional sweeps and reclaims."""
        if self.daily_stopped:
            return

        # Check news volatility freeze
        is_frozen, freeze_reason = self.news_filter.is_freeze_active()
        if is_frozen:
            print(f"🛡️ [NEWS GUARD] Setup scanning paused on {symbol}: {freeze_reason}")
            return

        signals = self.detector.evaluate_bars(df, levels)
        if not signals:
            return

        # Check latest signal (on last closed bar)
        latest_sig = signals[-1]
        last_bar_idx = len(df) - 1
        if latest_sig.bar_index >= last_bar_idx - 1:
            self.total_signals += 1
            print("\n" + "🔥" * 35)
            print(f"   VASR SETUP DETECTED: {symbol} [{latest_sig.direction.value}]")
            print("🔥" * 35)
            print(f"Swept Level:     {latest_sig.swept_level_name} (${latest_sig.swept_level_price:.2f})")
            print(f"Extreme Price:   ${latest_sig.sweep_extreme_price:.2f}")
            print(f"Reclaim Close:   ${latest_sig.reclaim_price:.2f}")
            print(f"Score:           {latest_sig.score} points")
            print(f"Score Breakdown: {', '.join([f'{name} (+{pts})' for name, pts in latest_sig.score_breakdown])}")
            print(f"Stop Loss:       ${latest_sig.stop_loss_price:.2f} (Risk: ${latest_sig.risk_r_dollars:.2f})")
            print(f"Target 1 (POC):  ${latest_sig.target_1_price:.2f} (Reward: ${latest_sig.reward_t1_dollars:.2f} | R:R {latest_sig.rr_ratio_t1:.2f})")
            print(f"Target 2:        ${latest_sig.target_2_price:.2f}")
            print("─" * 70)

            # Stage pending paper limit order at reclaim level
            self.pending_orders[symbol] = {
                "signal": latest_sig,
                "limit_price": latest_sig.reclaim_price,
                "bars_remaining": 3,
                "placed_bar_idx": last_bar_idx,
            }
            print(f"📋 [PAPER ORDER] Limit {latest_sig.direction.value} placed @ ${latest_sig.reclaim_price:.2f} (Cancel in 3 bars if unfilled)\n")
            asyncio.create_task(
                self.notifier.notify_signal(
                    symbol=symbol,
                    direction=latest_sig.direction.value,
                    score=latest_sig.score,
                    entry_p=latest_sig.reclaim_price,
                    stop_p=latest_sig.stop_loss_price,
                    t1_p=latest_sig.target_1_price,
                    rr=latest_sig.rr_ratio_t1,
                )
            )

    def _check_pending_fill(self, symbol: str, pending: dict, high: float, low: float, close: float, t_ms: int) -> None:
        """Simulates limit fill over 3 bars."""
        sig: VASRSignal = pending["signal"]
        limit_p = pending["limit_price"]
        filled = False

        if sig.direction == SignalDirection.SHORT:
            if high >= limit_p:
                filled = True
        else:
            if low <= limit_p:
                filled = True

        if filled:
            # Position Sizing
            risk_usd = self.equity * self.risk_pct
            stop_dist = abs(limit_p - sig.stop_loss_price)
            pos_size = risk_usd / stop_dist if stop_dist > 0 else 0.01

            # Cap leverage at 3x
            max_size = (self.equity * 3.0) / limit_p
            pos_size = min(pos_size, max_size)

            entry_fee = limit_p * pos_size * 0.0002
            self.total_fees += entry_fee

            pos = ActivePaperPosition(
                symbol=symbol,
                signal=sig,
                entry_price=limit_p,
                position_size=pos_size,
                risk_usd=risk_usd,
                entry_time=t_ms / 1000.0,
                entry_bar=pending["placed_bar_idx"],
            )
            pos.fees_paid += entry_fee
            self.open_positions[symbol] = pos
            self.pending_orders[symbol] = None
            self.total_trades += 1

            print(f"✅ [PAPER FILL] {symbol} {sig.direction.value} {pos_size:.4f} units @ ${limit_p:.2f} | Risk: ${risk_usd:.2f} | Stop: ${sig.stop_loss_price:.2f}\n")
            asyncio.create_task(
                self.notifier.notify_fill(
                    symbol=symbol,
                    direction=sig.direction.value,
                    size=pos_size,
                    price=limit_p,
                    risk_usd=risk_usd,
                )
            )
        else:
            pending["bars_remaining"] -= 1
            if pending["bars_remaining"] <= 0:
                print(f"❌ [ORDER CANCELLED] {symbol} Limit @ ${limit_p:.2f} expired after 3 bars without fill.\n")
                self.pending_orders[symbol] = None

    def _update_position(self, pos: ActivePaperPosition, high: float, low: float, close: float, t_ms: int) -> None:
        """Manages active position stops, targets, and time stop."""
        pos.bars_held += 1
        is_short = (pos.direction == SignalDirection.SHORT)
        half_size = pos.position_size * 0.5

        # 1. Check Stop Loss
        if (is_short and high >= pos.active_stop) or (not is_short and low <= pos.active_stop):
            exit_price = pos.active_stop
            fee = exit_price * pos.remaining_size * 0.0005  # Taker fee on stop
            pos.fees_paid += fee
            self.total_fees += fee

            if pos.t1_hit:
                # 2nd half stopped at breakeven
                pnl = (pos.entry_price - exit_price) * half_size if is_short else (exit_price - pos.entry_price) * half_size
                pos.realized_pnl += pnl
                reason = "BREAKEVEN_STOP"
            else:
                pnl = (pos.entry_price - exit_price) * pos.position_size if is_short else (exit_price - pos.entry_price) * pos.position_size
                pos.realized_pnl += pnl
                reason = "FULL_STOP_LOSS"

            self._close_position(pos, exit_price, reason)
            return

        # 2. Check Target 1 (POC)
        if not pos.t1_hit:
            if (is_short and low <= pos.target_1) or (not is_short and high >= pos.target_1):
                pos.t1_hit = True
                pnl = (pos.entry_price - pos.target_1) * half_size if is_short else (pos.target_1 - pos.entry_price) * half_size
                fee = pos.target_1 * half_size * 0.0002
                pos.realized_pnl += pnl
                pos.fees_paid += fee
                self.total_fees += fee
                pos.remaining_size = half_size
                pos.active_stop = pos.entry_price  # Move stop to Breakeven
                print(f"🎯 [TARGET 1 HIT] {pos.symbol} 50% closed at ${pos.target_1:.2f} | Realized: +${pnl:.2f} | Stop moved to Breakeven (${pos.entry_price:.2f})\n")
                asyncio.create_task(
                    self.notifier.notify_target_1(
                        symbol=pos.symbol,
                        pnl_usd=pnl,
                        entry_price=pos.entry_price,
                    )
                )

        # 3. Check Target 2 (Runner)
        if pos.t1_hit and not pos.t2_hit:
            if (is_short and low <= pos.target_2) or (not is_short and high >= pos.target_2):
                pos.t2_hit = True
                pnl = (pos.entry_price - pos.target_2) * half_size if is_short else (pos.target_2 - pos.entry_price) * half_size
                fee = pos.target_2 * half_size * 0.0002
                pos.realized_pnl += pnl
                pos.fees_paid += fee
                self.total_fees += fee
                self._close_position(pos, pos.target_2, "TARGET_2_RUNNER")
                return

        # 4. Check Time Stop (45 bars)
        if pos.bars_held >= self.time_stop_bars:
            exit_price = close
            fee = exit_price * pos.remaining_size * 0.0002
            pos.fees_paid += fee
            self.total_fees += fee
            pnl = (pos.entry_price - exit_price) * pos.remaining_size if is_short else (exit_price - pos.entry_price) * pos.remaining_size
            pos.realized_pnl += pnl
            self._close_position(pos, exit_price, "TIME_STOP_45_BARS")

    def _close_position(self, pos: ActivePaperPosition, exit_price: float, reason: str) -> None:
        """Finalizes trade close and updates balance."""
        net_trade_pnl = pos.realized_pnl - pos.fees_paid
        self.equity += net_trade_pnl
        self.daily_pnl += net_trade_pnl
        self.total_pnl += net_trade_pnl

        if net_trade_pnl > 0:
            self.winning_trades += 1
        else:
            self.losing_trades += 1

        print("─" * 70)
        print(f"🏁 [TRADE CLOSED] {pos.symbol} | Reason: {reason}")
        print(f"Exit Price:      ${exit_price:.2f} | Bars Held: {pos.bars_held}")
        print(f"Net PnL:         ${net_trade_pnl:+.2f} (Fees Paid: ${pos.fees_paid:.2f})")
        print(f"Current Account: ${self.equity:.2f} (Today PnL: ${self.daily_pnl:+.2f})")
        print("─" * 70 + "\n")

        asyncio.create_task(
            self.notifier.notify_trade_close(
                symbol=pos.symbol,
                reason=reason,
                net_pnl=net_trade_pnl,
                equity=self.equity,
                day_pnl=self.daily_pnl,
            )
        )

        self.open_positions[pos.symbol] = None

        if self.daily_pnl <= -(self.capital * self.daily_loss_limit_pct):
            self.daily_stopped = True
            print(f"🛑 [CIRCUIT BREAKER] Daily Loss Limit Reached (-${abs(self.daily_pnl):.2f}). Quoting paused for today.\n")
            asyncio.create_task(self.notifier.notify_circuit_breaker(self.daily_pnl))

    async def _news_monitor_loop(self) -> None:
        """Background loop that polls global crypto news every 3 minutes for market-moving events."""
        print("[News Filter] Real-time breaking news & macro scanner active.")
        while self.is_running:
            try:
                # Run synchronous RSS request in thread
                events = await asyncio.to_thread(self.news_filter.check_news_sync)
                for ev in events:
                    # Notify Telegram of breaking market-moving news
                    await self.notifier.notify_news_freeze(
                        source=ev.source,
                        category=ev.category,
                        headline=ev.title,
                        duration_min=self.news_filter.freeze_duration_minutes,
                    )
            except Exception as e:
                pass
            await asyncio.sleep(self.news_filter.poll_interval_seconds)

    async def _dashboard_loop(self) -> None:
        """Periodic status update in terminal and periodic Telegram heartbeat."""
        minute_counter = 0
        while self.is_running:
            await asyncio.sleep(60.0)
            minute_counter += 1
            now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%H:%M:%S UTC")
            print(f"[{now_str}] Equity: ${self.equity:.2f} | Day PnL: ${self.daily_pnl:+.2f} | Trades: {self.total_trades} (W:{self.winning_trades}/L:{self.losing_trades})")
            active_status = []
            for sym in self.symbols:
                pos = self.open_positions.get(sym)
                lvl = self.active_levels.get(sym)
                if pos:
                    line = f"● {sym} OPEN: {pos.direction.value} from ${pos.entry_price:.2f}"
                    print(f"  {line}")
                    active_status.append(line)
                elif lvl:
                    line = f"○ {sym}: VAH=${lvl.vah:.1f} | POC=${lvl.poc:.1f} | VAL=${lvl.val:.1f}"
                    print(f"  {line}")
                    active_status.append(line)

            # Send heartbeat every 60 minutes
            if minute_counter % 60 == 0:
                asyncio.create_task(
                    self.notifier.notify_heartbeat(
                        equity=self.equity,
                        day_pnl=self.daily_pnl,
                        active_status=active_status,
                    )
                )

    def _print_final_summary(self) -> None:
        """Prints closing session report."""
        print("\n" + "=" * 70)
        print("         VASR PAPER TRADING SESSION SUMMARY")
        print("=" * 70)
        print(f"Initial Capital:   ${self.capital:.2f}")
        print(f"Final Balance:     ${self.equity:.2f} ({self.total_pnl / self.capital * 100:+.2f}%)")
        print(f"Total Signals:     {self.total_signals}")
        print(f"Total Trades:      {self.total_trades}")
        win_rate = (self.winning_trades / self.total_trades * 100.0) if self.total_trades > 0 else 0.0
        print(f"Win Rate:          {win_rate:.1f}% ({self.winning_trades} wins, {self.losing_trades} losses)")
        print(f"Total Fees Paid:   ${self.total_fees:.2f}")
        print(f"Net Realized PnL:  ${self.total_pnl:+.2f}")
        print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="VASR Live Scanner & Paper Trader")
    parser.add_argument("--symbols", default="ETHUSDT,BTCUSDT,SOLUSDT", help="Comma-separated symbols")
    parser.add_argument("--capital", type=float, default=100.0, help="Initial capital (default: $100.0)")
    parser.add_argument("--risk-pct", type=float, default=0.02, help="Risk percent per trade (default: 0.02 = 2 pct)")
    parser.add_argument("--min-score", type=int, default=5, help="Minimum scoring table points (default: 5)")
    parser.add_argument("--duration-sec", type=float, default=None, help="Auto-stop after seconds (optional)")

    args = parser.parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",")]

    trader = VASRPaperTrader(
        symbols=symbols,
        capital=args.capital,
        risk_pct=args.risk_pct,
        min_score=args.min_score,
    )

    asyncio.run(trader.start(duration_sec=args.duration_sec))


if __name__ == "__main__":
    main()
