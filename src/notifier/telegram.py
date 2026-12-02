"""
Telegram Notifier Module.
Sends real-time trade signals, fill notifications, risk alerts, and daily summaries
to the user's phone via Telegram Bot API.
"""

import asyncio
import os
from pathlib import Path
from typing import Optional
import requests


def _load_env_file() -> None:
    """Loads key=value pairs from a local .env file into os.environ if present."""
    root_dir = Path(__file__).resolve().parent.parent.parent
    for fname in [".env", ".env.example"]:
        env_path = root_dir / fname
        if env_path.exists():
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k = k.strip()
                            v = v.strip().strip("'\"")
                            if k and (k not in os.environ or not os.environ[k]):
                                os.environ[k] = v
            except Exception:
                pass


_load_env_file()


class TelegramNotifier:
    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id: Optional[str] = None,
        enabled: bool = True,
    ):
        _load_env_file()
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID", "")
        self.enabled = enabled and bool(self.bot_token and self.chat_id)

    async def send_message(self, text: str) -> bool:
        """Sends a markdown message to the configured Telegram chat (single deterministic transport)."""
        if not self.enabled:
            return False

        url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": text,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }

        try:
            r = await asyncio.to_thread(requests.post, url, json=payload, timeout=10)
            if r.status_code != 200:
                print(f"[Telegram] Send returned HTTP {r.status_code}: {r.text[:120]}")
                return False
            return True
        except Exception as e:
            print(f"[Telegram] Send failed: {e}")
            return False

    async def notify_signal(self, symbol: str, direction: str, score: int, entry_p: float, stop_p: float, t1_p: float, rr: float) -> None:
        msg = (
            f"🔥 *VASR SETUP DETECTED* 🔥\n"
            f"*Asset:* `{symbol}` ({direction})\n"
            f"*Score:* `{score} points`\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📍 *Entry:* `${entry_p:,.2f}`\n"
            f"🛑 *Stop Loss:* `${stop_p:,.2f}`\n"
            f"🎯 *Target 1 (POC):* `${t1_p:,.2f}`\n"
            f"📊 *R:R to T1:* `{rr:.2f}x`\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📋 _Paper limit order placed._"
        )
        await self.send_message(msg)

    async def notify_fill(self, symbol: str, direction: str, size: float, price: float, risk_usd: float) -> None:
        msg = (
            f"✅ *PAPER TRADE FILLED* ✅\n"
            f"*Asset:* `{symbol}` | *Direction:* `{direction}`\n"
            f"*Position Size:* `{size:.4f} units`\n"
            f"*Fill Price:* `${price:,.2f}`\n"
            f"*Risk:* `${risk_usd:.2f}` (2.0%)\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"⏳ _Managing 2-stage exits (50% TP at POC + BE runner)._"
        )
        await self.send_message(msg)

    async def notify_target_1(self, symbol: str, pnl_usd: float, entry_price: float) -> None:
        msg = (
            f"🎯 *TARGET 1 HIT (POC)* 🎯\n"
            f"*Asset:* `{symbol}`\n"
            f"*50% Closed Profit:* `+${pnl_usd:.2f}`\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"🛡️ _Stop-Loss moved to Breakeven (${entry_price:,.2f}). Risk is now $0.00!_"
        )
        await self.send_message(msg)

    async def notify_trade_close(self, symbol: str, reason: str, net_pnl: float, equity: float, day_pnl: float) -> None:
        icon = "💰" if net_pnl > 0 else "🛑"
        msg = (
            f"{icon} *TRADE CLOSED* {icon}\n"
            f"*Asset:* `{symbol}`\n"
            f"*Reason:* `{reason}`\n"
            f"*Trade Net PnL:* `{'pos' if net_pnl>=0 else ''}${net_pnl:+.2f}`\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"💼 *Account Balance:* `${equity:,.2f}`\n"
            f"📅 *Today's PnL:* `${day_pnl:+.2f}`"
        )
        await self.send_message(msg)

    async def notify_circuit_breaker(self, daily_loss: float) -> None:
        msg = (
            f"🚨 *CIRCUIT BREAKER TRIGGERED* 🚨\n"
            f"Daily loss limit hit (`-${abs(daily_loss):.2f}`).\n"
            f"Trading paused for the day to protect your capital."
        )
        await self.send_message(msg)

    async def notify_bot_started(self, symbols: list, capital: float, risk_pct: float) -> None:
        msg = (
            f"🟢 *BOT STARTED & SCANNING 24/7* 🟢\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"*Tracking Assets:* `{', '.join(symbols)}`\n"
            f"*Account Capital:* `${capital:.2f}`\n"
            f"*Risk per Trade:* `{risk_pct*100:.1f}%` (${capital*risk_pct:.2f})\n"
            f"*Strategy:* Value Area Sweep Reversal (VASR)\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"📡 _Connected to live Binance WebSocket feed._\n"
            f"_You will receive an alert as soon as a sweep setup forms._"
        )
        await self.send_message(msg)

    async def notify_heartbeat(self, equity: float, day_pnl: float, active_status: list) -> None:
        status_lines = "\n".join(active_status)
        msg = (
            f"💓 *SYSTEM HEARTBEAT (Active)* 💓\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"💼 *Account Equity:* `${equity:.2f}`\n"
            f"📅 *Today's PnL:* `${day_pnl:+.2f}`\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"*Market Levels Monitored:*\n{status_lines}\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"🟢 _Scanner active and watching every 1m bar._"
        )
        await self.send_message(msg)

    async def notify_news_freeze(self, source: str, category: str, headline: str, duration_min: int) -> None:
        msg = (
            f"📰 *BREAKING NEWS VOLATILITY FREEZE* 🚨\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"*Source:* `{source}` | *Category:* `{category}`\n"
            f"*Headline:* _{headline}_\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"🛡️ *Action:* `Entries Paused for {duration_min} mins`\n"
            f"Reason: High-impact event detected. Reversal entries frozen to prevent being run over by runaway momentum."
        )
        await self.send_message(msg)
