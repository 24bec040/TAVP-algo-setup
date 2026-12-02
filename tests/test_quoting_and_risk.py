import pytest
from src.strategy.risk_manager import RiskManager, ExitUrgency
from src.strategy.quoting_engine import QuotingEngine, OrderAction
from src.strategy.fair_value import BookState
from src.strategy.toxicity_filter import ToxicityAction
from src.strategy.volume_profile import ProfileAnchorDecision, MarketRegime


def test_risk_manager_inventory_skew():
    rm = RiskManager(max_net_position_btc=1.0, inventory_skew_gamma=0.01)

    # Zero inventory -> 0 skew
    assert rm.compute_inventory_skew() == 0.0

    # Fill buy 0.5 BTC
    rm.on_fill(side="BUY", price=90000.0, qty=0.5, fee_paid=0.0)
    # Long inventory should produce negative skew (lower bids & asks to unload)
    assert rm.compute_inventory_skew() < 0.0

    # Fill sell 1.0 BTC -> net position -0.5 BTC
    rm.on_fill(side="SELL", price=90000.0, qty=1.0, fee_paid=0.0)
    # Short inventory should produce positive skew (higher bids & asks to buy back)
    assert rm.compute_inventory_skew() > 0.0


def test_risk_manager_hard_stop_loss():
    rm = RiskManager(max_net_position_btc=1.0, stop_loss_ticks=10, tick_size=0.50)
    # Long 0.5 BTC at 90,000
    rm.on_fill(side="BUY", price=90000.0, qty=0.5, timestamp_ns=1000)

    # Price drops 12 ticks (from 90,000 to 89,994)
    urgency, reason = rm.check_exit_triggers(current_mid_price=89994.0, current_time_ns=2000)
    assert urgency == ExitUrgency.AGGRESSIVE_IOC
    assert "ADVERSE_STOP" in reason


def test_risk_manager_time_stop():
    rm = RiskManager(
        max_net_position_btc=1.0,
        passive_exit_timeout_sec=5.0,
        aggressive_exit_timeout_sec=15.0,
    )
    t0 = 1_000_000_000_000
    rm.on_fill(side="BUY", price=90000.0, qty=0.5, timestamp_ns=t0)

    # After 6 seconds -> passive unwind
    urgency_6s, _ = rm.check_exit_triggers(90000.0, current_time_ns=t0 + 6_000_000_000)
    assert urgency_6s == ExitUrgency.PASSIVE_UNWIND

    # After 16 seconds -> aggressive exit
    urgency_16s, _ = rm.check_exit_triggers(90000.0, current_time_ns=t0 + 16_000_000_000)
    assert urgency_16s == ExitUrgency.AGGRESSIVE_IOC


def test_quoting_engine_post_only_constraints():
    qe = QuotingEngine(tick_size=0.50, maker_fee_rate=0.0002, base_spread_ticks=2)
    rm = RiskManager(max_net_position_btc=1.0)
    book = BookState(bid_price=90000.0, bid_qty=1.0, ask_price=90001.0, ask_qty=1.0, timestamp_ns=1000)

    profile_dec = ProfileAnchorDecision(
        regime=MarketRegime.CHOP_POC_HVN,
        quote_bids=True,
        quote_asks=True,
        bid_spread_multiplier=1.0,
        ask_spread_multiplier=1.0,
        bias_direction=0,
    )

    instructions = qe.evaluate_quotes(
        delta_book=book,
        fair_price=90000.5,
        signal_bps=0.0,
        toxicity_action=ToxicityAction.ALLOW_BOTH,
        profile_decision=profile_dec,
        risk_manager=rm,
        current_time_ns=1000,
    )

    # Should place both bid and ask
    bids = [i for i in instructions if i.side == "BUY" and i.action == OrderAction.PLACE]
    asks = [i for i in instructions if i.side == "SELL" and i.action == OrderAction.PLACE]

    assert len(bids) == 1
    assert len(asks) == 1
    # Post-only constraints
    assert bids[0].price < book.ask_price
    assert asks[0].price > book.bid_price
    assert bids[0].post_only is True
    assert asks[0].post_only is True
