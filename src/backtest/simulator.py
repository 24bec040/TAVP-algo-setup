"""
Event-Driven L2 Market Making Simulator with Queue Modeling & Adverse Selection Tracking.
Simulates order book matching with exact FIFO queue tracking, maker/taker fee accounting,
and post-fill price displacement analysis.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

from config.settings import SystemConfig
from src.strategy.core_engine import LeadLagStrategyEngine
from src.strategy.quoting_engine import OrderAction, QuoteInstruction
from src.backtest.queue_tracker import QueueTracker, QueueOrder


@dataclass
class FillRecord:
    fill_id: int
    timestamp_ns: int
    side: str
    price: float
    qty: float
    fee_paid: float
    is_maker: bool
    queue_wait_ms: float
    # Subsequent Delta mid-prices for adverse selection profiling
    mid_at_fill: float
    mid_100ms: Optional[float] = None
    mid_250ms: Optional[float] = None
    mid_500ms: Optional[float] = None
    mid_1000ms: Optional[float] = None
    mid_5000ms: Optional[float] = None

    @property
    def edge_500ms_bps(self) -> Optional[float]:
        if self.mid_500ms is None or self.price <= 0:
            return None
        direction = 1.0 if self.side == "BUY" else -1.0
        return direction * ((self.mid_500ms - self.price) / self.price) * 10_000.0


@dataclass
class SimulationResult:
    total_trades: int
    maker_fills: int
    aggressive_exits: int
    total_volume_btc: float
    gross_pnl_usd: float
    total_fees_usd: float
    net_pnl_usd: float
    net_pnl_bps: float
    sharpe_ratio: float
    max_drawdown_usd: float
    max_drawdown_pct: float
    adverse_selection_stats: Dict[str, float]
    fills: List[FillRecord]
    pnl_curve: List[float]


class L2MarketMakingSimulator:
    def __init__(self, config: SystemConfig):
        self.config = config
        self.engine = LeadLagStrategyEngine(config)
        self.queue_tracker = QueueTracker()

        self.fills: List[FillRecord] = []
        self.order_counter = 0
        self.fill_counter = 0

        # Mapping order_id -> placed_timestamp_ns
        self.order_placement_times: Dict[str, int] = {}

        # Price history buffer for resolving forward mid-prices (timestamp_ns, mid_price)
        self.mid_history: List[tuple[int, float]] = []
        self.pnl_curve: List[float] = []

    def run(self, events_df: pd.DataFrame) -> SimulationResult:
        """
        Replays an event dataframe chronologically.
        Dataframe columns expected:
        - timestamp_ns: int
        - event_type: "BINANCE_BOOK" | "DELTA_BOOK" | "DELTA_TRADE"
        - bid_price, bid_qty, ask_price, ask_qty (for BOOK events)
        - price, qty, is_buyer_maker (for TRADE events)
        """
        sorted_events = events_df.sort_values("timestamp_ns").reset_index(drop=True)

        for _, row in sorted_events.iterrows():
            t_ns = int(row["timestamp_ns"])
            ev_type = row["event_type"]

            if ev_type == "BINANCE_BOOK":
                instructions = self.engine.on_binance_book(
                    bid_price=float(row["bid_price"]),
                    bid_qty=float(row["bid_qty"]),
                    ask_price=float(row["ask_price"]),
                    ask_qty=float(row["ask_qty"]),
                    timestamp_ns=t_ns,
                )
                self._execute_instructions(instructions, t_ns)

            elif ev_type == "DELTA_BOOK":
                bid_p = float(row["bid_price"])
                bid_q = float(row["bid_qty"])
                ask_p = float(row["ask_price"])
                ask_q = float(row["ask_qty"])
                mid_p = (bid_p + ask_p) / 2.0
                self.mid_history.append((t_ns, mid_p))

                # Update queue depth at current prices
                self.queue_tracker.on_depth_update("BUY", bid_p, bid_q, t_ns)
                self.queue_tracker.on_depth_update("SELL", ask_p, ask_q, t_ns)

                instructions = self.engine.on_delta_book(
                    bid_price=bid_p,
                    bid_qty=bid_q,
                    ask_price=ask_p,
                    ask_qty=ask_q,
                    timestamp_ns=t_ns,
                )
                self._execute_instructions(instructions, t_ns)

            elif ev_type == "DELTA_TRADE":
                trade_p = float(row["price"])
                trade_q = float(row["qty"])
                is_bm = bool(row["is_buyer_maker"])

                self.engine.on_trade("DELTA", trade_p, trade_q, is_bm, t_ns)

                # Check if this trade matched against our resting quotes in queue
                matched_fills = self.queue_tracker.on_trade(trade_p, trade_q, is_bm, t_ns)
                for q_order, filled_qty in matched_fills:
                    self._process_maker_fill(q_order, trade_p, filled_qty, t_ns)

            # Record cumulative PnL milestone
            curr_pos = self.engine.risk_manager.position
            self.pnl_curve.append(curr_pos.realized_pnl + curr_pos.unrealized_pnl)

        # Backfill post-fill mid prices for adverse selection statistics
        self._backfill_forward_mid_prices()

        # Unwind any leftover net position at the last available mid-price (aggressive exit)
        self._unwind_final_inventory()

        return self._generate_report()

    def _execute_instructions(
        self, instructions: List[QuoteInstruction], timestamp_ns: int
    ) -> None:
        delta_book = self.engine.fair_value_engine.delta_state
        if not delta_book:
            return

        for inst in instructions:
            if inst.action == OrderAction.CANCEL:
                if inst.order_id:
                    self.queue_tracker.cancel_order(inst.order_id)
                    self.engine.quoting_engine.on_order_canceled(inst.order_id, inst.side)
                    self.order_placement_times.pop(inst.order_id, None)

            elif inst.action == OrderAction.PLACE:
                self.order_counter += 1
                oid = f"ORD_{self.order_counter}"
                self.order_placement_times[oid] = timestamp_ns

                if inst.post_only:
                    # Determine existing depth ahead at this price
                    depth_ahead = 0.0
                    if inst.side == "BUY" and abs(inst.price - delta_book.bid_price) < 1e-4:
                        depth_ahead = delta_book.bid_qty
                    elif inst.side == "SELL" and abs(inst.price - delta_book.ask_price) < 1e-4:
                        depth_ahead = delta_book.ask_qty

                    self.queue_tracker.place_order(
                        order_id=oid,
                        side=inst.side,
                        price=inst.price,
                        qty=inst.qty,
                        current_book_depth_at_price=depth_ahead,
                        timestamp_ns=timestamp_ns,
                    )
                    self.engine.quoting_engine.on_order_ack(
                        order_id=oid,
                        side=inst.side,
                        price=inst.price,
                        qty=inst.qty,
                        queue_ahead=depth_ahead,
                    )
                else:
                    # Immediate taker fill (Aggressive stop execution)
                    self._process_aggressive_fill(inst.side, inst.price, inst.qty, timestamp_ns)

    def _process_maker_fill(
        self, order: QueueOrder, fill_price: float, filled_qty: float, timestamp_ns: int
    ) -> None:
        self.fill_counter += 1
        placed_time = self.order_placement_times.get(order.order_id, timestamp_ns)
        queue_wait_ms = (timestamp_ns - placed_time) / 1_000_000.0

        # Maker fee (typically 0.02% or negative if rebate)
        fee = fill_price * filled_qty * self.config.delta.maker_fee_rate

        delta_mid = (
            self.engine.fair_value_engine.delta_state.mid_price
            if self.engine.fair_value_engine.delta_state
            else fill_price
        )

        fill_rec = FillRecord(
            fill_id=self.fill_counter,
            timestamp_ns=timestamp_ns,
            side=order.side,
            price=fill_price,
            qty=filled_qty,
            fee_paid=fee,
            is_maker=True,
            queue_wait_ms=queue_wait_ms,
            mid_at_fill=delta_mid,
        )
        self.fills.append(fill_rec)

        # Notify strategy engine
        self.engine.on_fill(order.side, fill_price, filled_qty, fee, timestamp_ns)
        self.engine.quoting_engine.on_order_canceled(order.order_id, order.side)

    def _process_aggressive_fill(
        self, side: str, fill_price: float, qty: float, timestamp_ns: int
    ) -> None:
        self.fill_counter += 1
        # Taker fee (typically 0.05%)
        fee = fill_price * qty * self.config.delta.taker_fee_rate
        delta_mid = (
            self.engine.fair_value_engine.delta_state.mid_price
            if self.engine.fair_value_engine.delta_state
            else fill_price
        )

        fill_rec = FillRecord(
            fill_id=self.fill_counter,
            timestamp_ns=timestamp_ns,
            side=side,
            price=fill_price,
            qty=qty,
            fee_paid=fee,
            is_maker=False,
            queue_wait_ms=0.0,
            mid_at_fill=delta_mid,
        )
        self.fills.append(fill_rec)

        # Notify strategy engine
        self.engine.on_fill(side, fill_price, qty, fee, timestamp_ns)

    def _backfill_forward_mid_prices(self) -> None:
        """Looks ahead in mid_history to compute adverse selection at 100ms, 250ms, 500ms, 1s, 5s."""
        if not self.mid_history:
            return

        times = np.array([m[0] for m in self.mid_history])
        mids = np.array([m[1] for m in self.mid_history])

        horizons = {
            "100ms": 100_000_000,
            "250ms": 250_000_000,
            "500ms": 500_000_000,
            "1000ms": 1_000_000_000,
            "5000ms": 5_000_000_000,
        }

        for fill in self.fills:
            t = fill.timestamp_ns
            for h_name, h_ns in horizons.items():
                target_t = t + h_ns
                idx = np.searchsorted(times, target_t)
                if idx < len(mids):
                    val = float(mids[idx])
                    if h_name == "100ms":
                        fill.mid_100ms = val
                    elif h_name == "250ms":
                        fill.mid_250ms = val
                    elif h_name == "500ms":
                        fill.mid_500ms = val
                    elif h_name == "1000ms":
                        fill.mid_1000ms = val
                    elif h_name == "5000ms":
                        fill.mid_5000ms = val

    def _unwind_final_inventory(self) -> None:
        pos = self.engine.risk_manager.position.net_position
        if abs(pos) > 1e-6 and self.mid_history:
            last_t, last_mid = self.mid_history[-1]
            unwind_side = "SELL" if pos > 0 else "BUY"
            self._process_aggressive_fill(unwind_side, last_mid, abs(pos), last_t)

    def _generate_report(self) -> SimulationResult:
        maker_fills = [f for f in self.fills if f.is_maker]
        taker_fills = [f for f in self.fills if not f.is_maker]

        total_volume = sum(f.qty for f in self.fills)
        total_fees = sum(f.fee_paid for f in self.fills)
        realized_pnl = self.engine.risk_manager.position.realized_pnl
        net_pnl = realized_pnl
        gross_pnl = net_pnl + total_fees

        notional_volume = sum(f.price * f.qty for f in self.fills)
        net_pnl_bps = (net_pnl / notional_volume * 10_000.0) if notional_volume > 0 else 0.0

        # Sharpe ratio from cumulative PnL increments
        if len(self.pnl_curve) > 1:
            diffs = np.diff(self.pnl_curve)
            mean_ret = np.mean(diffs)
            std_ret = np.std(diffs)
            sharpe = (mean_ret / std_ret * np.sqrt(365 * 24 * 3600 * 10)) if std_ret > 1e-9 else 0.0
        else:
            sharpe = 0.0

        # Max drawdown
        peak = -1e9
        max_dd_usd = 0.0
        for val in self.pnl_curve:
            if val > peak:
                peak = val
            dd = peak - val
            if dd > max_dd_usd:
                max_dd_usd = dd

        max_dd_pct = (max_dd_usd / peak * 100.0) if peak > 0 else 0.0

        # Compute adverse selection stats across horizons
        adverse_stats: Dict[str, float] = {}
        for h_str, attr in [
            ("edge_100ms_bps", "mid_100ms"),
            ("edge_250ms_bps", "mid_250ms"),
            ("edge_500ms_bps", "mid_500ms"),
            ("edge_1000ms_bps", "mid_1000ms"),
            ("edge_5000ms_bps", "mid_5000ms"),
        ]:
            edges = []
            for f in maker_fills:
                f_mid = getattr(f, attr)
                if f_mid is not None and f.price > 0:
                    direction = 1.0 if f.side == "BUY" else -1.0
                    edge_bps = direction * ((f_mid - f.price) / f.price) * 10_000.0
                    edges.append(edge_bps)
            adverse_stats[h_str] = float(np.mean(edges)) if edges else 0.0

        return SimulationResult(
            total_trades=len(self.fills),
            maker_fills=len(maker_fills),
            aggressive_exits=len(taker_fills),
            total_volume_btc=total_volume,
            gross_pnl_usd=gross_pnl,
            total_fees_usd=total_fees,
            net_pnl_usd=net_pnl,
            net_pnl_bps=net_pnl_bps,
            sharpe_ratio=float(sharpe),
            max_drawdown_usd=max_dd_usd,
            max_drawdown_pct=max_dd_pct,
            adverse_selection_stats=adverse_stats,
            fills=self.fills,
            pnl_curve=self.pnl_curve,
        )
