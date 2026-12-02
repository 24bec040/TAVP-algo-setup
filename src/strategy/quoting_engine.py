"""
Quoting and Execution Engine.
Generates post-only limit orders on Delta at Fair Value +/- offset (offset >= expected fees + margin).
Applies cancel-and-replace drift thresholds, queue position filters, toxicity & profile skews,
and sanity guards against illiquid or blown-out books.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, List, Dict, Tuple
import math

from src.strategy.fair_value import BookState
from src.strategy.toxicity_filter import ToxicityAction
from src.strategy.volume_profile import ProfileAnchorDecision
from src.strategy.risk_manager import RiskManager, ExitUrgency


class OrderAction(Enum):
    PLACE = "PLACE"
    CANCEL = "CANCEL"
    MODIFY = "MODIFY"
    HOLD = "HOLD"


@dataclass
class ActiveOrder:
    order_id: str
    side: str           # "BUY" or "SELL"
    price: float
    qty: float
    placed_time_ns: int
    queue_ahead_qty: float = 0.0  # Estimated volume resting ahead of us at this price level


@dataclass
class QuoteInstruction:
    action: OrderAction
    side: str
    price: float
    qty: float
    reason: str
    order_id: Optional[str] = None
    post_only: bool = True


class QuotingEngine:
    def __init__(
        self,
        tick_size: float = 0.50,
        maker_fee_rate: float = 0.0002,   # 0.02% (2 bps)
        min_profit_margin_bps: float = 0.5,
        base_spread_ticks: int = 2,
        cancel_drift_ticks: int = 1,
        max_queue_contracts_ahead: float = 10.0,
        max_allowed_spread_ticks: int = 8,
        min_top_depth_btc: float = 0.1,
        order_size_btc: float = 0.01,
    ):
        self.tick_size = tick_size
        self.maker_fee_rate = maker_fee_rate
        self.min_profit_margin_bps = min_profit_margin_bps
        self.base_spread_ticks = base_spread_ticks
        self.cancel_drift_ticks = cancel_drift_ticks
        self.max_queue_contracts_ahead = max_queue_contracts_ahead
        self.max_allowed_spread_ticks = max_allowed_spread_ticks
        self.min_top_depth_btc = min_top_depth_btc
        self.order_size_btc = order_size_btc

        # Active resting orders tracked locally
        self.active_bid: Optional[ActiveOrder] = None
        self.active_ask: Optional[ActiveOrder] = None

    def round_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 4)

    def calculate_minimum_offset(self, price: float) -> float:
        """
        Minimum half-spread offset to cover round-trip maker fees plus required profit margin:
        Required return per side >= maker_fee_rate + (min_profit_margin_bps * 1e-4)
        """
        fee_margin_bps = (self.maker_fee_rate * 10_000.0) + self.min_profit_margin_bps
        offset_dollars = price * (fee_margin_bps / 10_000.0)
        # Ensure at least base_spread_ticks
        min_tick_offset = self.base_spread_ticks * self.tick_size
        return max(offset_dollars, min_tick_offset)

    def evaluate_quotes(
        self,
        delta_book: BookState,
        fair_price: float,
        signal_bps: float,
        toxicity_action: ToxicityAction,
        profile_decision: ProfileAnchorDecision,
        risk_manager: RiskManager,
        current_time_ns: int,
    ) -> List[QuoteInstruction]:
        """
        Generates quote instructions for Delta:
        - Post-only placement or cancel-replace
        - Queue trimming
        - Risk / toxicity suppression
        - Emergency stops
        """
        instructions: List[QuoteInstruction] = []

        # 1. Check Exit / Stop Triggers from Risk Manager
        urgency, stop_reason = risk_manager.check_exit_triggers(
            delta_book.mid_price, current_time_ns
        )

        if urgency == ExitUrgency.AGGRESSIVE_IOC:
            # Emergency exit: cancel all resting maker quotes and execute aggressive market exit
            if self.active_bid:
                instructions.append(
                    QuoteInstruction(
                        action=OrderAction.CANCEL,
                        side="BUY",
                        price=self.active_bid.price,
                        qty=self.active_bid.qty,
                        reason=f"Emergency aggressive exit: {stop_reason}",
                        order_id=self.active_bid.order_id,
                    )
                )
                self.active_bid = None
            if self.active_ask:
                instructions.append(
                    QuoteInstruction(
                        action=OrderAction.CANCEL,
                        side="SELL",
                        price=self.active_ask.price,
                        qty=self.active_ask.qty,
                        reason=f"Emergency aggressive exit: {stop_reason}",
                        order_id=self.active_ask.order_id,
                    )
                )
                self.active_ask = None

            # Generate IOC exit order in opposite direction of inventory
            net_pos = risk_manager.position.net_position
            if net_pos > 0:
                # Sell to close long
                instructions.append(
                    QuoteInstruction(
                        action=OrderAction.PLACE,
                        side="SELL",
                        price=delta_book.bid_price,  # Cross spread
                        qty=abs(net_pos),
                        reason=f"Aggressive stop close long: {stop_reason}",
                        post_only=False,
                    )
                )
            elif net_pos < 0:
                # Buy to close short
                instructions.append(
                    QuoteInstruction(
                        action=OrderAction.PLACE,
                        side="BUY",
                        price=delta_book.ask_price,  # Cross spread
                        qty=abs(net_pos),
                        reason=f"Aggressive stop close short: {stop_reason}",
                        post_only=False,
                    )
                )
            return instructions

        # 2. Delta Book Sanity Guards
        spread_ticks = delta_book.spread / self.tick_size
        book_too_wide = spread_ticks > self.max_allowed_spread_ticks
        book_too_thin = (
            delta_book.bid_qty < self.min_top_depth_btc
            or delta_book.ask_qty < self.min_top_depth_btc
        )

        if book_too_wide or book_too_thin or toxicity_action == ToxicityAction.HALT_ALL:
            # Unsafe market conditions: cancel resting quotes and pause
            reason = "Book too wide" if book_too_wide else ("Book too thin" if book_too_thin else "Toxicity HALT_ALL")
            if self.active_bid:
                instructions.append(
                    QuoteInstruction(
                        action=OrderAction.CANCEL,
                        side="BUY",
                        price=self.active_bid.price,
                        qty=self.active_bid.qty,
                        reason=f"Sanity pause: {reason}",
                        order_id=self.active_bid.order_id,
                    )
                )
                self.active_bid = None
            if self.active_ask:
                instructions.append(
                    QuoteInstruction(
                        action=OrderAction.CANCEL,
                        side="SELL",
                        price=self.active_ask.price,
                        qty=self.active_ask.qty,
                        reason=f"Sanity pause: {reason}",
                        order_id=self.active_ask.order_id,
                    )
                )
                self.active_ask = None
            return instructions

        # 3. Compute Base Offset and Adjustments
        base_offset = self.calculate_minimum_offset(delta_book.mid_price)
        inventory_skew = risk_manager.compute_inventory_skew()

        # Apply profile spread multipliers
        bid_offset = base_offset * profile_decision.bid_spread_multiplier
        ask_offset = base_offset * profile_decision.ask_spread_multiplier

        # Target prices centered around fair price + inventory reservation skew
        raw_target_bid = fair_price - bid_offset + inventory_skew
        raw_target_ask = fair_price + ask_offset + inventory_skew

        target_bid = self.round_tick(raw_target_bid)
        target_ask = self.round_tick(raw_target_ask)

        # Enforce Post-Only Boundaries: Bid strictly < best ask; Ask strictly > best bid
        if target_bid >= delta_book.ask_price:
            target_bid = self.round_tick(delta_book.ask_price - self.tick_size)
        if target_ask <= delta_book.bid_price:
            target_ask = self.round_tick(delta_book.bid_price + self.tick_size)

        # 4. Determine Allowability on Bid Side
        allow_bid = (
            toxicity_action not in (ToxicityAction.PAUSE_BIDS, ToxicityAction.HALT_ALL)
            and profile_decision.quote_bids
            and risk_manager.can_quote_bids(self.order_size_btc)
            and urgency != ExitUrgency.PASSIVE_UNWIND or (risk_manager.position.net_position < 0)
        )

        # 5. Determine Allowability on Ask Side
        allow_ask = (
            toxicity_action not in (ToxicityAction.PAUSE_ASKS, ToxicityAction.HALT_ALL)
            and profile_decision.quote_asks
            and risk_manager.can_quote_asks(self.order_size_btc)
            and urgency != ExitUrgency.PASSIVE_UNWIND or (risk_manager.position.net_position > 0)
        )

        # If PASSIVE_UNWIND is triggered, quote exclusively on the unwind side at top of book
        if urgency == ExitUrgency.PASSIVE_UNWIND:
            if risk_manager.position.net_position > 0:
                allow_bid = False
                allow_ask = True
                target_ask = max(delta_book.ask_price, self.round_tick(delta_book.bid_price + self.tick_size))
            elif risk_manager.position.net_position < 0:
                allow_ask = False
                allow_bid = True
                target_bid = min(delta_book.bid_price, self.round_tick(delta_book.ask_price - self.tick_size))

        # 6. Process Bid Quotes
        instructions.extend(
            self._handle_side_quote(
                side="BUY",
                allow=allow_bid,
                target_price=target_bid,
                active_order=self.active_bid,
                best_opposite=delta_book.ask_price,
            )
        )

        # 7. Process Ask Quotes
        instructions.extend(
            self._handle_side_quote(
                side="SELL",
                allow=allow_ask,
                target_price=target_ask,
                active_order=self.active_ask,
                best_opposite=delta_book.bid_price,
            )
        )

        return instructions

    def _handle_side_quote(
        self,
        side: str,
        allow: bool,
        target_price: float,
        active_order: Optional[ActiveOrder],
        best_opposite: float,
    ) -> List[QuoteInstruction]:
        out: List[QuoteInstruction] = []

        if not allow:
            if active_order:
                out.append(
                    QuoteInstruction(
                        action=OrderAction.CANCEL,
                        side=side,
                        price=active_order.price,
                        qty=active_order.qty,
                        reason=f"Side {side} quoting suppressed by risk/toxicity/profile",
                        order_id=active_order.order_id,
                    )
                )
                if side == "BUY":
                    self.active_bid = None
                else:
                    self.active_ask = None
            return out

        # Active order exists: check queue and drift
        if active_order:
            price_drift_ticks = abs(target_price - active_order.price) / self.tick_size
            queue_too_deep = active_order.queue_ahead_qty > self.max_queue_contracts_ahead

            # Post-only violation check
            post_only_violation = (
                (side == "BUY" and active_order.price >= best_opposite)
                or (side == "SELL" and active_order.price <= best_opposite)
            )

            if price_drift_ticks >= self.cancel_drift_ticks or queue_too_deep or post_only_violation:
                reason = (
                    f"Drift {price_drift_ticks:.1f} ticks >= {self.cancel_drift_ticks}"
                    if price_drift_ticks >= self.cancel_drift_ticks
                    else (f"Queue ahead {active_order.queue_ahead_qty:.1f} > {self.max_queue_contracts_ahead}" if queue_too_deep else "Post-only protection")
                )
                out.append(
                    QuoteInstruction(
                        action=OrderAction.CANCEL,
                        side=side,
                        price=active_order.price,
                        qty=active_order.qty,
                        reason=reason,
                        order_id=active_order.order_id,
                    )
                )
                out.append(
                    QuoteInstruction(
                        action=OrderAction.PLACE,
                        side=side,
                        price=target_price,
                        qty=self.order_size_btc,
                        reason=f"Replace with target {target_price}",
                        post_only=True,
                    )
                )
        else:
            # No resting order: place new post-only quote
            out.append(
                QuoteInstruction(
                    action=OrderAction.PLACE,
                    side=side,
                    price=target_price,
                    qty=self.order_size_btc,
                    reason=f"New quote at target {target_price}",
                    post_only=True,
                )
            )

        return out

    def on_order_ack(self, order_id: str, side: str, price: float, qty: float, queue_ahead: float = 0.0) -> None:
        """Register newly placed active order."""
        active = ActiveOrder(
            order_id=order_id,
            side=side,
            price=price,
            qty=qty,
            placed_time_ns=0,
            queue_ahead_qty=queue_ahead,
        )
        if side == "BUY":
            self.active_bid = active
        else:
            self.active_ask = active

    def on_order_canceled(self, order_id: str, side: str) -> None:
        if side == "BUY" and self.active_bid and self.active_bid.order_id == order_id:
            self.active_bid = None
        elif side == "SELL" and self.active_ask and self.active_ask.order_id == order_id:
            self.active_ask = None

    def on_trade_fill_check(
        self, price: float, qty: float, is_buyer_maker: bool
    ) -> Optional[Tuple[str, float, float]]:
        """
        Simulates queue depletion and passive fill on incoming trades on the venue.
        - If is_buyer_maker is True (seller was aggressive, taker sell): checks resting BID.
        - If is_buyer_maker is False (buyer was aggressive, taker buy): checks resting ASK.
        Returns: Optional (side, fill_price, fill_qty) if resting quote gets filled.
        """
        # Taker sell -> aggressive sell hits our resting bid
        if is_buyer_maker and self.active_bid:
            if price <= self.active_bid.price:
                if self.active_bid.queue_ahead_qty > 0:
                    self.active_bid.queue_ahead_qty = max(0.0, self.active_bid.queue_ahead_qty - qty)
                else:
                    # Queue exhausted: our order fills
                    filled_side = "BUY"
                    fill_p = self.active_bid.price
                    fill_q = self.active_bid.qty
                    self.active_bid = None
                    return (filled_side, fill_p, fill_q)

        # Taker buy -> aggressive buy lifts our resting ask
        elif not is_buyer_maker and self.active_ask:
            if price >= self.active_ask.price:
                if self.active_ask.queue_ahead_qty > 0:
                    self.active_ask.queue_ahead_qty = max(0.0, self.active_ask.queue_ahead_qty - qty)
                else:
                    filled_side = "SELL"
                    fill_p = self.active_ask.price
                    fill_q = self.active_ask.qty
                    self.active_ask = None
                    return (filled_side, fill_p, fill_q)

        return None

    def update_queue_ahead(self, side: str, remaining_ahead: float) -> None:
        if side == "BUY" and self.active_bid:
            self.active_bid.queue_ahead_qty = remaining_ahead
        elif side == "SELL" and self.active_ask:
            self.active_ask.queue_ahead_qty = remaining_ahead
