"""
Binance USD-M Futures Async WebSocket Feed Client.
Subscribes to real-time best bid/ask (bookTicker), L2 depth, and trade streams.
"""

import asyncio
from typing import Callable, Optional
import aiohttp
import orjson

from config.settings import BinanceConfig


class BinanceFuturesClient:
    def __init__(
        self,
        config: BinanceConfig,
        on_book_callback: Optional[Callable[[float, float, float, float, int], None]] = None,
        on_trade_callback: Optional[Callable[[float, float, bool, int], None]] = None,
    ):
        self.config = config
        self.on_book_callback = on_book_callback
        self.on_trade_callback = on_trade_callback
        self.is_running = False

    async def start(self) -> None:
        self.is_running = True
        stream_url = (
            f"{self.config.ws_base_url.replace('/ws', '')}/stream?streams="
            f"{self.config.symbol.lower()}@bookTicker/"
            f"{self.config.symbol.lower()}@trade"
        )

        while self.is_running:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(stream_url) as ws:
                        print(f"[BinanceClient] Connected to Binance stream: {stream_url}")
                        async for msg in ws:
                            if not self.is_running:
                                break
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                data = orjson.loads(msg.data)
                                stream = data.get("stream", "")
                                payload = data.get("data", {})

                                if "bookTicker" in stream and self.on_book_callback:
                                    self.on_book_callback(
                                        float(payload.get("b", 0.0)),
                                        float(payload.get("B", 0.0)),
                                        float(payload.get("a", 0.0)),
                                        float(payload.get("A", 0.0)),
                                        payload.get("T", 0) * 1_000_000,
                                    )
                                elif "trade" in stream and self.on_trade_callback:
                                    self.on_trade_callback(
                                        float(payload.get("p", 0.0)),
                                        float(payload.get("q", 0.0)),
                                        bool(payload.get("m", False)),
                                        payload.get("T", 0) * 1_000_000,
                                    )
            except Exception as e:
                print(f"[BinanceClient] WS error: {e}. Reconnecting in 2s...")
                await asyncio.sleep(2.0)

    def stop(self) -> None:
        self.is_running = False
