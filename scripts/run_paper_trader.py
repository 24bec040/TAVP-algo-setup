"""
CLI Script: Live Real-Time Paper Trader for Lead-Lag Microprice Maker.
Streams live market data from Binance Futures and Delta Exchange,
runs the 5 strategy components in real time, and logs quotes, toxicity states,
and paper executions.
"""

import argparse
import asyncio
import os
import signal
import sys
from typing import Optional, List, Dict
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from config.settings import SystemConfig
from src.strategy.core_engine import LeadLagStrategyEngine
from src.exchange.delta_client import DeltaClient
from src.exchange.binance_client import BinanceFuturesClient


class PaperTrader:
    def __init__(self, config: SystemConfig):
        self.config = config
        self.engine = LeadLagStrategyEngine(config)
        self.delta_client = DeltaClient(config.delta, mock_mode=True)
        self.binance_client: BinanceFuturesClient
        self.is_running = False
        self.quote_counter = 0
        self.total_fills = 0
        self.total_filled_vol = 0.0
        self.total_fees_paid = 0.0

    async def start(self, duration_sec: Optional[float] = None) -> None:
        self.is_running = True
        print("\n" + "=" * 65)
        print("   LEAD-LAG MICROPRICE MAKER - REAL-TIME PAPER TRADER")
        print("=" * 65)
        print(f"Leader Venue:   Binance Futures ({self.config.binance.symbol})")
        print(f"Follower Venue: Delta Exchange ({self.config.delta.symbol})")
        print(f"Max Position:   {self.config.risk.max_net_position_btc} BTC")
        print(f"Maker Fee Rate: {self.config.delta.maker_fee_rate * 100:.3f}%")
        print("=" * 65 + "\n")

        self.binance_client = BinanceFuturesClient(
            config=self.config.binance,
            on_book_callback=self._on_binance_book,
            on_trade_callback=self._on_binance_trade,
        )

        tasks = [
            asyncio.create_task(self.binance_client.start()),
            asyncio.create_task(self._run_delta_stream()),
            asyncio.create_task(self._dashboard_loop()),
        ]

        if duration_sec:
            async def auto_stop():
                await asyncio.sleep(duration_sec)
                self.is_running = False
                self.binance_client.stop()
            tasks.append(asyncio.create_task(auto_stop()))

        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            self.is_running = False
            self.binance_client.stop()
            await self.delta_client.close()
            pos = self.engine.risk_manager.position
            print("\n" + "=" * 65)
            print("         LEAD-LAG PAPER TRADING SESSION SUMMARY")
            print("=" * 65)
            print(f"Total Quotes Placed / Modified: {self.quote_counter}")
            print(f"Total Passive Fills Executed:  {self.total_fills}")
            print(f"Total Volume Filled:           {self.total_filled_vol:.4f} BTC")
            print(f"Total Fees Paid (Maker):       ${self.total_fees_paid:.4f}")
            print(f"Ending Net Inventory:          {pos.net_position:+.4f} BTC")
            print(f"Realized PnL:                  ${pos.realized_pnl:+.4f}")
            print(f"Unrealized PnL:                ${pos.unrealized_pnl:+.4f}")
            print(f"Net Total PnL:                 ${pos.realized_pnl + pos.unrealized_pnl - self.total_fees_paid:+.4f}")
            print("=" * 65)
            print("[PaperTrader] Session closed successfully.")

    def _on_binance_book(self, bid_p: float, bid_q: float, ask_p: float, ask_q: float, t_ns: int) -> None:
        t_local = time.time_ns()
        instructions = self.engine.on_binance_book(bid_p, bid_q, ask_p, ask_q, t_local)
        for inst in instructions:
            self._handle_instruction(inst, t_local)

    def _on_binance_trade(self, price: float, qty: float, is_buyer_maker: bool, t_ns: int) -> None:
        t_local = time.time_ns()
        self.engine.on_trade("BINANCE", price, qty, is_buyer_maker, t_local)

    async def _run_delta_stream(self) -> None:
        import aiohttp
        import orjson

        ws_url = self.config.delta.ws_url
        symbol = self.config.delta.symbol

        while self.is_running:
            try:
                async with aiohttp.ClientSession() as session:
                    async with session.ws_connect(ws_url) as ws:
                        print(f"[PaperTrader] Connected to Delta stream: {ws_url}")
                        sub_msg = {
                            "type": "subscribe",
                            "payload": {
                                "channels": [
                                    {"name": "v2/ticker", "symbols": [symbol]},
                                    {"name": "all_trades", "symbols": [symbol]},
                                ]
                            },
                        }
                        await ws.send_str(orjson.dumps(sub_msg).decode("utf-8"))

                        async for msg in ws:
                            if not self.is_running:
                                break
                            if msg.type == aiohttp.WSMsgType.TEXT:
                                t_local = time.time_ns()
                                data = orjson.loads(msg.data)
                                channel = data.get("type") or data.get("channel", "")

                                if channel == "v2/ticker":
                                    quotes = data.get("quotes") or {}
                                    bid_p = float(quotes.get("best_bid") or data.get("best_bid", 0.0) or 0.0)
                                    bid_q = float(quotes.get("bid_size") or data.get("best_bid_size", 0.0) or 0.0)
                                    ask_p = float(quotes.get("best_ask") or data.get("best_ask", 0.0) or 0.0)
                                    ask_q = float(quotes.get("ask_size") or data.get("best_ask_size", 0.0) or 0.0)

                                    if bid_p > 0 and ask_p > 0:
                                        insts = self.engine.on_delta_book(bid_p, bid_q, ask_p, ask_q, t_local)
                                        for inst in insts:
                                            self._handle_instruction(inst, t_local)

                                elif channel == "all_trades":
                                    for tr in data.get("trades", [data]):
                                        p = float(tr.get("price", 0.0) or 0.0)
                                        q = float(tr.get("size", 0.0) or 0.0)
                                        if p > 0 and q > 0:
                                            is_bm = (tr.get("buyer_role") == "maker")
                                            self.engine.on_trade("DELTA", p, q, is_bm, t_local)

                                            # Check if this trade matched our resting post-only quote
                                            fill = self.engine.quoting_engine.on_trade_fill_check(p, q, is_bm)
                                            if fill:
                                                side, fill_p, fill_q = fill
                                                fee = fill_p * fill_q * self.config.delta.maker_fee_rate
                                                self.engine.on_fill(side, fill_p, fill_q, fee, t_local)
                                                self.total_fills += 1
                                                self.total_filled_vol += fill_q
                                                self.total_fees_paid += fee
                                                pos = self.engine.risk_manager.position
                                                print(
                                                    f"\n🎯 [PAPER FILL] {side} {fill_q:.3f} BTC @ ${fill_p:.1f} | "
                                                    f"Fee: ${fee:.4f} | Pos: {pos.net_position:+.3f} BTC | "
                                                    f"Realized PnL: ${pos.realized_pnl:+.4f}\n"
                                                )
            except Exception as e:
                print(f"[PaperTrader] Delta WS reconnecting: {e}")
                await asyncio.sleep(2.0)

    def _handle_instruction(self, inst, timestamp_ns: int) -> None:
        self.quote_counter += 1
        if inst.action.value == "PLACE":
            oid = f"PAPER_{self.quote_counter}"
            self.engine.quoting_engine.on_order_ack(oid, inst.side, inst.price, inst.qty, queue_ahead=0.5)
        elif inst.action.value == "CANCEL":
            if inst.order_id:
                self.engine.quoting_engine.on_order_canceled(inst.order_id, inst.side)

    async def _dashboard_loop(self) -> None:
        while self.is_running:
            await asyncio.sleep(3.0)
            fv = self.engine.fair_value_engine
            b_book = fv.binance_state
            d_book = fv.delta_state
            if not b_book or not d_book:
                continue

            sig_bps, sig_dlr, fair_p = fv.compute_signal()
            tox_action, vpin, flow_imb = self.engine.toxicity_filter.evaluate_toxicity()
            pos = self.engine.risk_manager.position

            print(
                f"[TICK] Binance: ${b_book.mid_price:.1f} | Delta: ${d_book.mid_price:.1f} | "
                f"Sig: {sig_bps:+.2f} bps | Fair: ${fair_p:.1f} | "
                f"VPIN: {vpin:.2f} ({tox_action.value}) | Pos: {pos.net_position:+.3f} BTC | "
                f"PnL: ${pos.realized_pnl + pos.unrealized_pnl:+.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Live Paper Trading Runner")
    parser.add_argument("--duration-sec", type=float, default=60.0, help="Run duration in seconds")
    parser.add_argument("--use-india", action="store_true", help="Connect to Delta India")

    args = parser.parse_args()
    cfg = SystemConfig()
    cfg.delta.use_india = args.use_india

    trader = PaperTrader(cfg)
    asyncio.run(trader.start(duration_sec=args.duration_sec))


if __name__ == "__main__":
    main()
