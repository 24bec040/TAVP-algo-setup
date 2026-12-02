"""
High-Precision Dual-Feed Recorder for Binance Futures and Delta Exchange.
Synchronizes timestamps on the local clock (time.time_ns()) alongside exchange timestamps.
Streams order book top/depth and trade prints asynchronously to disk with zero network blocking.
"""

import asyncio
import json
import os
import signal
import sys
import time
from dataclasses import asdict, dataclass
from typing import Optional
import aiohttp
import orjson
import pandas as pd

from config.settings import BinanceConfig, DeltaConfig


@dataclass
class NormalizedRecord:
    timestamp_local_ns: int
    timestamp_exchange_ms: int
    exchange: str            # "BINANCE" or "DELTA"
    event_type: str          # "BOOK" or "TRADE"
    symbol: str
    bid_price: Optional[float] = None
    bid_qty: Optional[float] = None
    ask_price: Optional[float] = None
    ask_qty: Optional[float] = None
    trade_price: Optional[float] = None
    trade_qty: Optional[float] = None
    is_buyer_maker: Optional[bool] = None  # True if seller aggressive; False if buyer aggressive


class DualFeedRecorder:
    def __init__(
        self,
        binance_config: BinanceConfig,
        delta_config: DeltaConfig,
        output_dir: str = "data/raw",
        flush_interval_sec: float = 2.0,
        batch_size: int = 1000,
    ):
        self.binance_config = binance_config
        self.delta_config = delta_config
        self.output_dir = output_dir
        self.flush_interval_sec = flush_interval_sec
        self.batch_size = batch_size

        os.makedirs(self.output_dir, exist_ok=True)

        self.queue: asyncio.Queue[NormalizedRecord] = asyncio.Queue()
        self.is_running = False
        self.records_captured = 0

    async def start(self, duration_sec: Optional[float] = None) -> None:
        """Starts recording feeds concurrently."""
        self.is_running = True
        print(f"[Recorder] Initializing feeds: Binance ({self.binance_config.symbol}) & Delta ({self.delta_config.symbol})...")
        print(f"[Recorder] Output directory: {self.output_dir}")

        tasks = [
            asyncio.create_task(self._run_binance_feed()),
            asyncio.create_task(self._run_delta_feed()),
            asyncio.create_task(self._run_disk_writer()),
        ]

        if duration_sec:
            async def auto_stop():
                await asyncio.sleep(duration_sec)
                print(f"[Recorder] Duration of {duration_sec}s reached. Stopping...")
                self.is_running = False

            tasks.append(asyncio.create_task(auto_stop()))

        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.is_running = False
            await self._flush_remaining()
            print(f"[Recorder] Shutdown complete. Total records captured: {self.records_captured}")

    async def _run_binance_feed(self) -> None:
        """Connects to Binance USD-M WebSocket streams (bookTicker and trade)."""
        stream_url = (
            f"{self.binance_config.ws_base_url}/stream?streams="
            f"{self.binance_config.symbol.lower()}@bookTicker/"
            f"{self.binance_config.symbol.lower()}@trade"
        )

        while self.is_running:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(stream_url) as ws:
                        print(f"[Recorder] Connected to Binance WebSocket: {stream_url}")
                        async for msg in ws:
                            if not self.is_running:
                                break
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                t_local = time.time_ns()
                                data = orjson.loads(msg.data)
                                stream = data.get("stream", "")
                                payload = data.get("data", {})

                                if "bookTicker" in stream:
                                    rec = NormalizedRecord(
                                        timestamp_local_ns=t_local,
                                        timestamp_exchange_ms=payload.get("T", int(t_local / 1e6)),
                                        exchange="BINANCE",
                                        event_type="BOOK",
                                        symbol=payload.get("s", self.binance_config.symbol),
                                        bid_price=float(payload.get("b", 0.0)),
                                        bid_qty=float(payload.get("B", 0.0)),
                                        ask_price=float(payload.get("a", 0.0)),
                                        ask_qty=float(payload.get("A", 0.0)),
                                    )
                                    await self.queue.put(rec)
                                    self.records_captured += 1

                                elif "trade" in stream:
                                    rec = NormalizedRecord(
                                        timestamp_local_ns=t_local,
                                        timestamp_exchange_ms=payload.get("T", int(t_local / 1e6)),
                                        exchange="BINANCE",
                                        event_type="TRADE",
                                        symbol=payload.get("s", self.binance_config.symbol),
                                        trade_price=float(payload.get("p", 0.0)),
                                        trade_qty=float(payload.get("q", 0.0)),
                                        is_buyer_maker=bool(payload.get("m", False)),
                                    )
                                    await self.queue.put(rec)
                                    self.records_captured += 1

            except Exception as e:
                print(f"[Recorder] Binance WS error: {e}. Reconnecting in 2s...")
                await asyncio.sleep(2.0)

    async def _run_delta_feed(self) -> None:
        """Connects to Delta Exchange WebSocket streams (l2_updates and all_trades)."""
        ws_url = self.delta_config.ws_url
        sub_symbol = self.delta_config.symbol

        # Local L2 orderbook state
        delta_bids: dict[float, float] = {}
        delta_asks: dict[float, float] = {}

        while self.is_running:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(ws_url) as ws:
                        print(f"[Recorder] Connected to Delta WebSocket: {ws_url}")
                        # Subscribe to channels
                        sub_payload = {
                            "type": "subscribe",
                            "payload": {
                                "channels": [
                                    {"name": "l2_updates", "symbols": [sub_symbol]},
                                    {"name": "v2/ticker", "symbols": [sub_symbol]},
                                    {"name": "all_trades", "symbols": [sub_symbol]},
                                ]
                            },
                        }
                        await ws.send_str(json.dumps(sub_payload))

                        async for msg in ws:
                            if not self.is_running:
                                break
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                t_local = time.time_ns()
                                data = orjson.loads(msg.data)
                                msg_type = data.get("type", "")

                                if msg_type == "l2_updates":
                                    action = data.get("action", "")
                                    if action == "snapshot":
                                        delta_bids.clear()
                                        delta_asks.clear()

                                    for item in data.get("bids", []):
                                        p, s = float(item[0]), float(item[1])
                                        if s == 0:
                                            delta_bids.pop(p, None)
                                        else:
                                            delta_bids[p] = s

                                    for item in data.get("asks", []):
                                        p, s = float(item[0]), float(item[1])
                                        if s == 0:
                                            delta_asks.pop(p, None)
                                        else:
                                            delta_asks[p] = s

                                    if delta_bids and delta_asks:
                                        best_bid = max(delta_bids.keys())
                                        best_ask = min(delta_asks.keys())
                                        best_bid_q = delta_bids[best_bid]
                                        best_ask_q = delta_asks[best_ask]

                                        rec = NormalizedRecord(
                                            timestamp_local_ns=t_local,
                                            timestamp_exchange_ms=data.get("timestamp", int(t_local / 1e6)),
                                            exchange="DELTA",
                                            event_type="BOOK",
                                            symbol=data.get("symbol", sub_symbol),
                                            bid_price=best_bid,
                                            bid_qty=best_bid_q,
                                            ask_price=best_ask,
                                            ask_qty=best_ask_q,
                                        )
                                        await self.queue.put(rec)
                                        self.records_captured += 1

                                elif msg_type == "all_trades":
                                    for tr in data.get("trades", [data]):
                                        trade_p = float(tr.get("price", 0.0) or 0.0)
                                        trade_q = float(tr.get("size", 0.0) or 0.0)
                                        if trade_p > 0 and trade_q > 0:
                                            # Delta "seller_taker" or "buyer_role"
                                            # If buyer is maker, seller is aggressor -> is_buyer_maker=True
                                            is_bm = (tr.get("buyer_role") == "maker" or tr.get("aggressor_side") == "sell")
                                            rec = NormalizedRecord(
                                                timestamp_local_ns=t_local,
                                                timestamp_exchange_ms=tr.get("timestamp", int(t_local / 1e6)),
                                                exchange="DELTA",
                                                event_type="TRADE",
                                                symbol=data.get("symbol", sub_symbol),
                                                trade_price=trade_p,
                                                trade_qty=trade_q,
                                                is_buyer_maker=is_bm,
                                            )
                                            await self.queue.put(rec)
                                            self.records_captured += 1

            except Exception as e:
                print(f"[Recorder] Delta WS error: {e}. Reconnecting in 2s...")
                await asyncio.sleep(2.0)

    async def _run_disk_writer(self) -> None:
        """Batches and writes records to Parquet or compressed files in background."""
        buffer: list[NormalizedRecord] = []
        last_flush = time.time()

        while self.is_running:
            try:
                try:
                    rec = await asyncio.wait_for(self.queue.get(), timeout=0.5)
                    buffer.append(rec)
                except asyncio.TimeoutError:
                    pass

                now = time.time()
                if buffer and (len(buffer) >= self.batch_size or (now - last_flush) >= self.flush_interval_sec):
                    self._flush_batch(buffer)
                    buffer = []
                    last_flush = now

            except Exception as e:
                print(f"[Recorder] Disk writer error: {e}")

    def _flush_batch(self, batch: list[NormalizedRecord]) -> None:
        if not batch:
            return
        df = pd.DataFrame([asdict(r) for r in batch])
        ts = int(time.time())
        filename = os.path.join(self.output_dir, f"feed_{ts}_{len(batch)}.parquet")
        df.to_parquet(filename, compression="snappy", index=False)

    async def _flush_remaining(self) -> None:
        buffer = []
        while not self.queue.empty():
            buffer.append(await self.queue.get())
        if buffer:
            self._flush_batch(buffer)
