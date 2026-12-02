"""
Integrated Strategy Engine:
Unifies Fair Value Leader-Follower, Flow Toxicity, Volume Profile Anchors,
Quoting & Queue Control, and Inventory/Risk Management.
"""

from typing import List, Optional, Tuple
import time

from config.settings import SystemConfig
from src.strategy.fair_value import FairValueEngine, BookState
from src.strategy.toxicity_filter import ToxicityFilter, ToxicityAction
from src.strategy.volume_profile import VolumeProfileAnchor, ProfileAnchorDecision
from src.strategy.quoting_engine import QuotingEngine, QuoteInstruction
from src.strategy.risk_manager import RiskManager


class LeadLagStrategyEngine:
    def __init__(self, config: SystemConfig):
        self.config = config

        # 1. Fair Value Engine (Leader Binance, Follower Delta)
        self.fair_value_engine = FairValueEngine(
            lookback_window_ms=config.fair_value.lookback_window_ms,
            signal_threshold_bps=config.fair_value.signal_threshold_bps,
            weight_binance_lead=config.fair_value.weight_binance_lead,
        )

        # 2. Flow Toxicity Filter
        self.toxicity_filter = ToxicityFilter(
            bucket_volume=config.toxicity.bucket_volume,
            num_buckets=config.toxicity.num_buckets,
            toxicity_threshold=config.toxicity.toxicity_threshold,
            imbalance_window_ms=config.toxicity.order_flow_imbalance_window_ms,
            imbalance_halt_threshold=config.toxicity.imbalance_halt_threshold,
        )

        # 3. Volume Profile Skew Anchor
        self.volume_profile = VolumeProfileAnchor(
            tick_size=config.volume_profile.tick_size,
            value_area_pct=config.volume_profile.value_area_pct,
            hvn_prominence=config.volume_profile.hvn_prominence,
            lvn_prominence=config.volume_profile.lvn_prominence,
        )

        # 4. Quoting Engine
        self.quoting_engine = QuotingEngine(
            tick_size=config.delta.tick_size,
            maker_fee_rate=config.delta.maker_fee_rate,
            min_profit_margin_bps=config.quoting.min_profit_margin_bps,
            base_spread_ticks=config.quoting.base_spread_ticks,
            cancel_drift_ticks=config.quoting.cancel_drift_ticks,
            max_queue_contracts_ahead=config.quoting.max_queue_contracts_ahead,
            max_allowed_spread_ticks=config.quoting.max_allowed_spread_ticks,
            min_top_depth_btc=config.quoting.min_top_depth_btc,
            order_size_btc=config.quoting.order_size_btc,
        )

        # 5. Inventory & Risk Manager
        self.risk_manager = RiskManager(
            max_net_position_btc=config.risk.max_net_position_btc,
            inventory_skew_gamma=config.risk.inventory_skew_gamma,
            passive_exit_timeout_sec=config.risk.passive_exit_timeout_sec,
            aggressive_exit_timeout_sec=config.risk.aggressive_exit_timeout_sec,
            stop_loss_ticks=config.risk.stop_loss_ticks,
            tick_size=config.delta.tick_size,
            max_daily_loss_usd=config.risk.max_daily_loss_usd,
        )

    def on_binance_book(
        self, bid_price: float, bid_qty: float, ask_price: float, ask_qty: float, timestamp_ns: int
    ) -> List[QuoteInstruction]:
        """Update leader book state and generate new quoting instructions if Delta book exists."""
        self.fair_value_engine.update_binance(
            bid_price, bid_qty, ask_price, ask_qty, timestamp_ns
        )
        return self._evaluate_cycle(timestamp_ns)

    def on_delta_book(
        self, bid_price: float, bid_qty: float, ask_price: float, ask_qty: float, timestamp_ns: int
    ) -> List[QuoteInstruction]:
        """Update follower book state and generate new quoting instructions."""
        self.fair_value_engine.update_delta(
            bid_price, bid_qty, ask_price, ask_qty, timestamp_ns
        )
        self.risk_manager.update_mark_price((bid_price + ask_price) / 2.0)
        return self._evaluate_cycle(timestamp_ns)

    def on_trade(
        self,
        exchange: str,
        price: float,
        qty: float,
        is_buyer_maker: bool,
        timestamp_ns: int,
    ) -> None:
        """Process incoming trade flow for toxicity filter and volume profile."""
        self.toxicity_filter.on_trade(price, qty, is_buyer_maker, timestamp_ns)
        if exchange.upper() == "DELTA":
            self.volume_profile.add_trade(price, qty, is_buyer_maker)

    def on_fill(
        self,
        side: str,
        price: float,
        qty: float,
        fee_paid: float,
        timestamp_ns: int,
    ) -> None:
        """Handle execution fill on Delta."""
        self.risk_manager.on_fill(side, price, qty, fee_paid, timestamp_ns)

    def _evaluate_cycle(self, timestamp_ns: int) -> List[QuoteInstruction]:
        delta_book = self.fair_value_engine.delta_state
        if delta_book is None or self.fair_value_engine.binance_state is None:
            return []

        # 1. Compute Fair Value and Lead-Lag Alpha Signal
        signal_bps, signal_dollars, fair_price = self.fair_value_engine.compute_signal(timestamp_ns)

        # 2. Evaluate Flow Toxicity
        toxicity_action, vpin, flow_imbalance = self.toxicity_filter.evaluate_toxicity(timestamp_ns)

        # 3. Evaluate Volume Profile Anchors
        profile_decision = self.volume_profile.evaluate_anchor(
            delta_book.mid_price, flow_imbalance
        )

        # 4. Generate Quoting Instructions
        return self.quoting_engine.evaluate_quotes(
            delta_book=delta_book,
            fair_price=fair_price,
            signal_bps=signal_bps,
            toxicity_action=toxicity_action,
            profile_decision=profile_decision,
            risk_manager=self.risk_manager,
            current_time_ns=timestamp_ns,
        )
