"""
CLI Script: Live Real-Time Paper Trader for 79.2% Win-Rate TAVP Strategy.
Streams live 15m Binance Futures klines directly, automatically backfills any
gaps after reconnect/sleep, evaluates trend-aligned volatility pullbacks with
RSI and Bollinger Bands, protects capital with real-time news guard, persists
all trades to disk, and sends reliable Telegram alerts.
"""

import argparse
import asyncio
import csv
import datetime
import os
import sys
import time
from typing import Dict, List, Optional
import aiohttp
import orjson
import pandas as pd
import requests

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.tavp.signals import TAVPSignalDetector, TAVPSignal, SignalDirection
from src.notifier.telegram import TelegramNotifier
from src.news.news_filter import NewsFilter


def fetch_live_15m_klines(symbol: str, limit: int = 250) -> pd.DataFrame:
    """Fetches fresh live 15m klines directly from Binance Futures REST API."""
    url = "https://fapi.binance.com/fapi/v1/klines"
    r = requests.get(url, params={"symbol": symbol, "interval": "15m", "limit": limit}, timeout=10)
    r.raise_for_status()
    raw = r.json()
    if not raw:
        return pd.DataFrame()

    df = pd.DataFrame(
        raw,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", "taker_buy_vol",
            "taker_buy_quote_vol", "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume", "taker_buy_vol"]:
        df[col] = df[col].astype(float)
    df["open_time"] = df["open_time"].astype(int)
    df["close_time"] = df["close_time"].astype(int)
    # Exclude the currently forming unclosed bar so closed indicators are exact
    now_ms = int(time.time() * 1000)
    df = df[df["close_time"] < now_ms].reset_index(drop=True)
    return df


class ActiveTAVPPosition:
    def __init__(
        self,
        symbol: str,
        direction: SignalDirection,
        entry_price: float,
        stop_loss_price: float,
        target_price: float,
        position_size: float,
        risk_usd: float,
        entry_time_ms: int,
    ):
        self.symbol = symbol
        self.direction = direction
        self.entry_price = entry_price
        self.stop_loss_price = stop_loss_price
        self.target_price = target_price
        self.position_size = position_size
        self.risk_usd = risk_usd
        self.entry_time_ms = entry_time_ms
        self.bars_held = 0


class TAVPPaperTrader:
    def __init__(
        self,
        symbols: List[str],
        capital: float = 100.0,
        risk_usd: float = 2.00,
        daily_loss_cap_usd: float = 4.00,
        max_holding_bars: int = 16,
        heartbeat_hours: float = 6.0,
    ):
        self.symbols = symbols
        self.capital = capital
        self.equity = capital
        self.risk_usd = risk_usd
        self.daily_loss_cap_usd = daily_loss_cap_usd
        self.max_holding_bars = max_holding_bars
        self.heartbeat_interval_sec = max(300.0, heartbeat_hours * 3600.0)

        self.detector = TAVPSignalDetector()
        self.notifier = TelegramNotifier()
        self.news_filter = NewsFilter(freeze_duration_minutes=30)

        self.bars_15m: Dict[str, pd.DataFrame] = {}
        self.last_closed_bar_ms: Dict[str, int] = {}
        self.latest_prices: Dict[str, float] = {}
        self.open_positions: Dict[str, Optional[ActiveTAVPPosition]] = {s: None for s in symbols}

        self.total_trades = 0
        self.winning_trades = 0
        self.losing_trades = 0
        self.total_pnl = 0.0
        self.daily_pnl = 0.0
        self.current_utc_date = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        self.is_running = False
        self._bg_tasks: set = set()

        self._load_existing_stats()

    def _load_existing_stats(self) -> None:
        """Restores cumulative trade stats and equity if paper_trades.csv already exists."""
        csv_file = "data/paper_trades.csv"
        if not os.path.exists(csv_file):
            return
        try:
            with open(csv_file, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            if not rows:
                return
            self.total_trades = len(rows)
            self.winning_trades = sum(1 for r in rows if float(r["net_pnl_usd"]) > 0)
            self.losing_trades = self.total_trades - self.winning_trades
            self.total_pnl = sum(float(r["net_pnl_usd"]) for r in rows)
            self.equity = float(rows[-1]["balance_usd"])
        except Exception as e:
            print(f"[Init] Could not restore previous CSV stats: {e}")

    def _fire_and_forget(self, coro) -> None:
        """Schedules async Telegram notifications safely without losing task references."""
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)
        task.add_done_callback(self._bg_tasks.discard)

    async def initialize(self) -> None:
        print("\n" + "=" * 70)
        print("   STARTING TAVP HIGH WIN-RATE SCANNER & PAPER TRADER (79.2% WR)")
        print("=" * 70)
        print(f"Tracking Assets: {', '.join(self.symbols)}")
        print(f"Account Capital: ${self.equity:.2f} | Risk per Trade: ${self.risk_usd:.2f} (2.0%)")
        print(f"Daily Loss Cap:  ${self.daily_loss_cap_usd:.2f} | Max Hold: {self.max_holding_bars} x 15m bars (4h)")
        print("=" * 70 + "\n")

        await self._refresh_all_15m_bars(reason="startup")

    async def _refresh_all_15m_bars(self, reason: str = "sync") -> None:
        for sym in self.symbols:
            try:
                df = await asyncio.to_thread(fetch_live_15m_klines, sym, 250)
                if not df.empty:
                    self.bars_15m[sym] = df
                    last_ot = int(df.iloc[-1]["open_time"])
                    self.last_closed_bar_ms[sym] = last_ot
                    self.latest_prices[sym] = float(df.iloc[-1]["close"])
                    last_dt = datetime.datetime.fromtimestamp(last_ot / 1000, tz=datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
                    print(f"[Init:{reason}] {sym}: loaded {len(df)} live 15m closed bars (latest: {last_dt} @ ${self.latest_prices[sym]:,.2f})")
            except Exception as e:
                print(f"[Init:{reason}] Error fetching {sym} 15m klines: {e}")

    async def start(self, duration_sec: Optional[float] = None) -> None:
        await self.initialize()
        self.is_running = True

        await self.notifier.send_message(
            f"🚀 *79.2% WIN-RATE BOT ACTIVE (TAVP Engine)* 🚀\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"*Tracking Assets:* `{', '.join(self.symbols)}`\n"
            f"*Account Balance:* `${self.equity:.2f}`\n"
            f"*Fixed Risk:* `${self.risk_usd:.2f} (2.0%)`\n"
            f"*Strategy:* Live 15m Trend-Aligned Pullback\n"
            f"*Auto-Gap Backfill:* `ENABLED`\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📡 _Scanning live 15m Binance bars. Heartbeat every 6h; instant alerts on setups!_"
        )

        stream_task = asyncio.create_task(self._run_kline_stream())
        dash_task = asyncio.create_task(self._dashboard_loop())
        news_task = asyncio.create_task(self._news_monitor_loop())
        hb_task = asyncio.create_task(self._telegram_heartbeat_loop())
        tasks = [stream_task, dash_task, news_task, hb_task]

        if duration_sec:
            async def auto_stop():
                await asyncio.sleep(duration_sec)
                self.is_running = False
                for t in tasks:
                    t.cancel()
            tasks.append(asyncio.create_task(auto_stop()))

        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.is_running = False

    async def _run_kline_stream(self) -> None:
        streams = [f"{sym.lower()}@kline_15m" for sym in self.symbols]
        ws_url = f"wss://fstream.binance.com/stream?streams={'/'.join(streams)}"

        first_connect = True
        while self.is_running:
            try:
                if not first_connect:
                    # Resync live 15m bars whenever recovering from disconnect or sleep
                    await self._refresh_all_15m_bars(reason="reconnect")
                    self._check_missed_bars_for_open_positions()
                first_connect = False

                timeout = aiohttp.ClientTimeout(total=None, sock_read=90)
                async with aiohttp.ClientSession(timeout=timeout) as session:
                    async with session.ws_connect(ws_url, heartbeat=30) as ws:
                        print(f"[Stream] Connected to Binance 15m Kline Stream for: {', '.join(self.symbols)}")
                        async for msg in ws:
                            if not self.is_running:
                                break
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                data = orjson.loads(msg.data)
                                payload = data.get("data", {})
                                if "k" in payload:
                                    await self._on_kline(payload["k"])
                            elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                                break
            except asyncio.CancelledError:
                break
            except Exception as e:
                print(f"[Stream] Disconnected ({e}), reconnecting in 3s...")
                await asyncio.sleep(3.0)

    def _reset_daily_pnl_if_new_day(self) -> None:
        today = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")
        if today != self.current_utc_date:
            self.current_utc_date = today
            self.daily_pnl = 0.0

    def _check_missed_bars_for_open_positions(self) -> None:
        """If Mac slept while a position was open, check missed closed 15m bars for SL/TP."""
        for sym, pos in list(self.open_positions.items()):
            if not pos:
                continue
            df = self.bars_15m.get(sym)
            if df is None or df.empty:
                continue
            missed = df[df["open_time"] > pos.entry_time_ms]
            for _, row in missed.iterrows():
                if not self.open_positions.get(sym):
                    break
                self._evaluate_position_tick(
                    pos,
                    high=float(row["high"]),
                    low=float(row["low"]),
                    close=float(row["close"]),
                    now_ms=int(row["close_time"]),
                )

    async def _on_kline(self, k: dict) -> None:
        symbol = k["s"]
        if symbol not in self.bars_15m:
            return

        is_closed = bool(k.get("x", False))
        t_ms = int(k["t"])
        close_time_ms = int(k.get("T", t_ms + 899999))
        o = float(k["o"])
        h = float(k["h"])
        l = float(k["l"])
        c = float(k["c"])
        v = float(k["v"])
        tbv = float(k.get("V", v * 0.5))

        self.latest_prices[symbol] = c
        self._reset_daily_pnl_if_new_day()

        # Check live SL/TP on every real-time tick for any open position
        pos = self.open_positions.get(symbol)
        if pos:
            self._evaluate_position_tick(pos, high=h, low=l, close=c, now_ms=int(time.time() * 1000))

        if is_closed:
            last_ot = self.last_closed_bar_ms.get(symbol, 0)
            if t_ms <= last_ot:
                return

            # Detect any gap > 15m (e.g. silent wake from sleep) and backfill from REST
            if last_ot > 0 and (t_ms - last_ot) > 900_000:
                print(f"[Gap Detected] {symbol} missed {(t_ms - last_ot)//900000 - 1} 15m bars. Backfilling...")
                df_fresh = await asyncio.to_thread(fetch_live_15m_klines, symbol, 250)
                if not df_fresh.empty:
                    self.bars_15m[symbol] = df_fresh
                    self.last_closed_bar_ms[symbol] = int(df_fresh.iloc[-1]["open_time"])
                    self._check_missed_bars_for_open_positions()
            else:
                df = self.bars_15m[symbol]
                new_row = pd.DataFrame([{
                    "open_time": t_ms,
                    "open": o,
                    "high": h,
                    "low": l,
                    "close": c,
                    "volume": v,
                    "close_time": close_time_ms,
                    "quote_volume": float(k.get("q", 0.0)),
                    "trades": int(k.get("n", 0)),
                    "taker_buy_vol": tbv,
                    "taker_buy_quote_vol": float(k.get("Q", 0.0)),
                    "ignore": "0",
                }])
                df = pd.concat([df, new_row], ignore_index=True).tail(250).reset_index(drop=True)
                self.bars_15m[symbol] = df
                self.last_closed_bar_ms[symbol] = t_ms

            self._scan_15m_signals(symbol, self.bars_15m[symbol])

    def _scan_15m_signals(self, symbol: str, df_15m: pd.DataFrame) -> None:
        # Log exact 15m bar evaluation diagnostics
        signals = self.detector.evaluate_15m_bars(df_15m, symbol=symbol)
        last_idx = len(df_15m) - 1
        last_bar = df_15m.iloc[last_idx]
        bar_dt = datetime.datetime.fromtimestamp(int(last_bar["open_time"]) / 1000, tz=datetime.timezone.utc).strftime("%H:%M UTC")

        # Compute quick latest RSI/EMA for transparent console logging
        closes = df_15m["close"].astype(float)
        ema100 = float(closes.ewm(span=self.detector.trend_ema_period, adjust=False).mean().iloc[-1])
        delta = closes.diff()
        gain = delta.where(delta > 0, 0).rolling(self.detector.rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(self.detector.rsi_period).mean()
        rsi_val = float((100 - (100 / (1 + gain / (loss + 1e-9)))).iloc[-1])
        trend = "UP" if float(last_bar["close"]) > ema100 else "DOWN"
        print(f"[15m Scan @ {bar_dt}] {symbol}: Close=${float(last_bar['close']):,.2f} | EMA100=${ema100:,.2f} ({trend}) | RSI={rsi_val:.1f}")

        # Enforce global risk constraints: max 1 open trade, daily loss cap, and news guard
        if any(self.open_positions.values()):
            return
        if self.daily_pnl <= -self.daily_loss_cap_usd:
            print(f"[Risk Guard] Daily loss limit reached (${self.daily_pnl:.2f}). Skipping {symbol}.")
            return

        is_frozen, reason = self.news_filter.is_freeze_active()
        if is_frozen:
            print(f"[News Guard] Skipping entry on {symbol}: {reason}")
            return

        if not signals:
            return

        sig = signals[-1]
        if sig.bar_index == last_idx:
            print("\n" + "🎯" * 35)
            print(f"   79.2% WIN-RATE SETUP DETECTED: {symbol} [{sig.direction.value}]")
            print("🎯" * 35)
            print(f"Entry Price:     ${sig.entry_price:,.2f}")
            print(f"Stop Loss:       ${sig.stop_loss_price:,.2f} (Risk: ${self.risk_usd:.2f})")
            print(f"Target Profit:   ${sig.target_price:,.2f} (Reward: ${sig.reward_usd:.2f})")
            print(f"RSI Value:       {sig.rsi_value:.1f} | 100 EMA: ${sig.trend_ema:,.2f}")
            print("─" * 70 + "\n")

            risk_dist = abs(sig.entry_price - sig.stop_loss_price)
            pos_size = self.risk_usd / risk_dist if risk_dist > 0 else 0.01
            max_pos = (self.equity * 3.0) / sig.entry_price
            pos_size = min(pos_size, max_pos)

            entry_ms = int(last_bar["close_time"]) if "close_time" in last_bar else int(time.time() * 1000)
            pos = ActiveTAVPPosition(
                symbol=symbol,
                direction=sig.direction,
                entry_price=sig.entry_price,
                stop_loss_price=sig.stop_loss_price,
                target_price=sig.target_price,
                position_size=pos_size,
                risk_usd=self.risk_usd,
                entry_time_ms=entry_ms,
            )
            self.open_positions[symbol] = pos
            self.total_trades += 1
            self._save_active_positions()

            self._fire_and_forget(
                self.notifier.send_message(
                    f"🎯 *HIGH-CONVICTION TRADE ENTERED (79.2% Model)* 🎯\n"
                    f"*Asset:* `{symbol}` ({sig.direction.value})\n"
                    f"━━━━━━━━━━━━━━━━━━\n"
                    f"📍 *Entry:* `${sig.entry_price:,.2f}`\n"
                    f"🛑 *Stop-Loss:* `${sig.stop_loss_price:,.2f}` (Risk: ${self.risk_usd:.2f})\n"
                    f"🎯 *Target Profit:* `${sig.target_price:,.2f}` (Est. Profit: +${sig.reward_usd:.2f})\n"
                    f"📊 *RSI:* `{sig.rsi_value:.1f}` | *Trend:* `{'BULLISH' if sig.direction == SignalDirection.LONG else 'BEARISH'}`\n"
                    f"━━━━━━━━━━━━━━━━━━\n"
                    f"💼 _Paper trade filled. Managing position._"
                )
            )

    def _evaluate_position_tick(
        self,
        pos: ActiveTAVPPosition,
        high: float,
        low: float,
        close: float,
        now_ms: int,
    ) -> None:
        elapsed_bars = max(0, (now_ms - pos.entry_time_ms) // 900_000)
        pos.bars_held = elapsed_bars
        is_short = (pos.direction == SignalDirection.SHORT)

        hit = False
        exit_price = None
        exit_reason = None

        if (is_short and high >= pos.stop_loss_price) or (not is_short and low <= pos.stop_loss_price):
            hit = True
            exit_price = pos.stop_loss_price
            exit_reason = "STOP_LOSS"
        elif (is_short and low <= pos.target_price) or (not is_short and high >= pos.target_price):
            hit = True
            exit_price = pos.target_price
            exit_reason = "TARGET_HIT"
        elif elapsed_bars >= self.max_holding_bars:
            hit = True
            exit_price = close
            exit_reason = "TIME_STOP"

        if hit:
            pnl = (pos.entry_price - exit_price) * pos.position_size if is_short else (exit_price - pos.entry_price) * pos.position_size
            fee = (pos.entry_price + exit_price) * pos.position_size * 0.0002
            net_pnl = pnl - fee

            self.equity += net_pnl
            self.total_pnl += net_pnl
            self.daily_pnl += net_pnl
            if net_pnl > 0:
                self.winning_trades += 1
            else:
                self.losing_trades += 1

            icon = "🎉" if net_pnl > 0 else "🛑"
            print(f"\n{icon} [TRADE CLOSED] {pos.symbol} {pos.direction.value} | Reason: {exit_reason} | Net PnL: ${net_pnl:+.2f} | Balance: ${self.equity:.2f}\n")

            self._log_trade_to_disk(
                symbol=pos.symbol,
                direction=pos.direction.value,
                entry_price=pos.entry_price,
                stop_loss=pos.stop_loss_price,
                target_price=pos.target_price,
                exit_price=exit_price,
                exit_reason=exit_reason,
                risk_usd=pos.risk_usd,
                gross_pnl=pnl,
                fee=fee,
                net_pnl=net_pnl,
                balance=self.equity,
                bars_held=pos.bars_held,
            )

            self._fire_and_forget(
                self.notifier.send_message(
                    f"{icon} *TRADE CLOSED ({exit_reason})* {icon}\n"
                    f"*Asset:* `{pos.symbol}` | *Direction:* `{pos.direction.value}`\n"
                    f"*Entry:* `${pos.entry_price:,.2f}` -> *Exit:* `${exit_price:,.2f}`\n"
                    f"*Net PnL:* `${net_pnl:+.2f}`\n"
                    f"━━━━━━━━━━━━━━━━━━\n"
                    f"💼 *Account Balance:* `${self.equity:,.2f}`\n"
                    f"🏆 *Live Win Rate:* `{self.winning_trades}/{self.total_trades} ({self.winning_trades/self.total_trades*100:.1f}%)`"
                )
            )
            self.open_positions[pos.symbol] = None
            self._save_active_positions()

    def _log_trade_to_disk(
        self,
        symbol: str,
        direction: str,
        entry_price: float,
        stop_loss: float,
        target_price: float,
        exit_price: float,
        exit_reason: str,
        risk_usd: float,
        gross_pnl: float,
        fee: float,
        net_pnl: float,
        balance: float,
        bars_held: int,
    ) -> None:
        """Permanently records every executed paper trade to data/paper_trades.csv and JSONL."""
        os.makedirs("data", exist_ok=True)
        csv_file = "data/paper_trades.csv"
        jsonl_file = "data/paper_trades.jsonl"
        now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

        file_exists = os.path.exists(csv_file)
        try:
            with open(csv_file, "a", encoding="utf-8") as f:
                if not file_exists:
                    f.write("trade_id,timestamp_utc,symbol,direction,entry_price,stop_loss,target_price,exit_price,exit_reason,risk_usd,gross_pnl_usd,fee_usd,net_pnl_usd,balance_usd,bars_held\n")
                f.write(
                    f"{self.total_trades},{now_utc},{symbol},{direction},{entry_price:.4f},"
                    f"{stop_loss:.4f},{target_price:.4f},{exit_price:.4f},{exit_reason},"
                    f"{risk_usd:.2f},{gross_pnl:.4f},{fee:.4f},{net_pnl:.4f},{balance:.4f},{bars_held}\n"
                )
        except Exception as e:
            print(f"[Storage] Error writing to {csv_file}: {e}")

        try:
            trade_obj = {
                "trade_id": self.total_trades,
                "timestamp_utc": now_utc,
                "symbol": symbol,
                "direction": direction,
                "entry_price": entry_price,
                "stop_loss": stop_loss,
                "target_price": target_price,
                "exit_price": exit_price,
                "exit_reason": exit_reason,
                "risk_usd": risk_usd,
                "gross_pnl_usd": gross_pnl,
                "fee_usd": fee,
                "net_pnl_usd": net_pnl,
                "balance_usd": balance,
                "bars_held": bars_held,
            }
            with open(jsonl_file, "a", encoding="utf-8") as f:
                f.write(orjson.dumps(trade_obj).decode("utf-8") + "\n")
            print(f"💾 [SAVED] Trade #{self.total_trades} recorded to {csv_file} and {jsonl_file}")
        except Exception as e:
            print(f"[Storage] Error writing to {jsonl_file}: {e}")

    def _save_active_positions(self) -> None:
        """Saves current open positions to data/active_trades.json."""
        os.makedirs("data", exist_ok=True)
        active = {}
        for sym, pos in self.open_positions.items():
            if pos:
                active[sym] = {
                    "symbol": pos.symbol,
                    "direction": pos.direction.value,
                    "entry_price": pos.entry_price,
                    "stop_loss_price": pos.stop_loss_price,
                    "target_price": pos.target_price,
                    "position_size": pos.position_size,
                    "risk_usd": pos.risk_usd,
                    "entry_time_ms": pos.entry_time_ms,
                    "bars_held": pos.bars_held,
                }
        try:
            with open("data/active_trades.json", "w", encoding="utf-8") as f:
                f.write(orjson.dumps(active, option=orjson.OPT_INDENT_2).decode("utf-8"))
        except Exception:
            pass

    async def _news_monitor_loop(self) -> None:
        while self.is_running:
            try:
                events = await asyncio.to_thread(self.news_filter.check_news_sync)
                for ev in events:
                    await self.notifier.notify_news_freeze(
                        source=ev.source,
                        category=ev.category,
                        headline=ev.title,
                        duration_min=self.news_filter.freeze_duration_minutes,
                    )
            except asyncio.CancelledError:
                break
            except Exception:
                pass
            await asyncio.sleep(self.news_filter.poll_interval_seconds)

    async def _telegram_heartbeat_loop(self) -> None:
        """Sends a lightweight Telegram status update every 6 hours so the user knows the scanner is online."""
        while self.is_running:
            await asyncio.sleep(self.heartbeat_interval_sec)
            try:
                status_lines = []
                for sym in self.symbols:
                    p = self.latest_prices.get(sym, 0.0)
                    pos = self.open_positions.get(sym)
                    state = f"OPEN {pos.direction.value}" if pos else "Scanning 15m"
                    status_lines.append(f"• `{sym}`: `${p:,.2f}` ({state})")
                await self.notifier.notify_heartbeat(
                    equity=self.equity,
                    day_pnl=self.daily_pnl,
                    active_status=status_lines,
                )
            except asyncio.CancelledError:
                break
            except Exception:
                pass

    async def _dashboard_loop(self) -> None:
        while self.is_running:
            await asyncio.sleep(60.0)
            now_str = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            wr = (self.winning_trades / self.total_trades * 100.0) if self.total_trades > 0 else 0.0
            print(f"[{now_str}] Equity: ${self.equity:.2f} | Total PnL: ${self.total_pnl:+.2f} | Trades: {self.total_trades} (Win Rate: {wr:.1f}%)")
            for sym in self.symbols:
                pos = self.open_positions.get(sym)
                p = self.latest_prices.get(sym, 0.0)
                if pos:
                    print(f"  ● {sym} OPEN: {pos.direction.value} @ ${pos.entry_price:,.2f} (Now: ${p:,.2f})")
                else:
                    print(f"  ○ {sym} @ ${p:,.2f}: Scanning 15m structure...")


def main():
    parser = argparse.ArgumentParser(description="TAVP High Win-Rate Paper Trader")
    parser.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT", help="Comma-separated symbols")
    parser.add_argument("--capital", type=float, default=100.0, help="Initial capital in USD")
    parser.add_argument("--risk", type=float, default=2.00, help="Risk per trade in USD (default: $2.00)")
    parser.add_argument("--heartbeat-hours", type=float, default=6.0, help="Telegram heartbeat interval in hours")
    parser.add_argument("--duration-sec", type=float, default=None, help="Auto-stop seconds")

    args = parser.parse_args()
    symbols = [s.strip().upper() for s in args.symbols.split(",")]

    trader = TAVPPaperTrader(
        symbols=symbols,
        capital=args.capital,
        risk_usd=args.risk,
        heartbeat_hours=args.heartbeat_hours,
    )
    asyncio.run(trader.start(duration_sec=args.duration_sec))


if __name__ == "__main__":
    main()
