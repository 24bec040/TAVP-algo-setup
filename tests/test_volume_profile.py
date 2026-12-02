import pytest
from src.strategy.volume_profile import VolumeProfileAnchor, MarketRegime


def test_volume_profile_poc_and_value_area():
    vp = VolumeProfileAnchor(tick_size=0.50, value_area_pct=0.70)

    # Add trades creating a bell curve centered at 90,000
    vp.add_trade(89998.0, 5.0, False)
    vp.add_trade(89999.0, 15.0, False)
    vp.add_trade(90000.0, 50.0, False)  # POC
    vp.add_trade(90001.0, 15.0, False)
    vp.add_trade(90002.0, 5.0, False)

    levels = vp.calculate_levels()
    assert levels.poc == 90000.0
    assert levels.val <= 90000.0
    assert levels.vah >= 90000.0
    assert levels.total_volume == 90.0


def test_volume_profile_regime_anchoring():
    vp = VolumeProfileAnchor(tick_size=0.50)

    # Establish profile centered at 90000 with low volume node at 90020
    for _ in range(50):
        vp.add_trade(90000.0, 2.0, False)
    vp.add_trade(90010.0, 5.0, False)

    # 1. At POC: should recommend CHOP regime with tight 1.0x quoting
    dec_poc = vp.evaluate_anchor(90000.0, flow_imbalance=0.0)
    assert dec_poc.regime == MarketRegime.CHOP_POC_HVN
    assert dec_poc.quote_bids is True
    assert dec_poc.quote_asks is True
    assert dec_poc.bid_spread_multiplier == 1.0

    # 2. Well outside Value Area (e.g. 90050) with positive delta
    dec_trend = vp.evaluate_anchor(90050.0, flow_imbalance=0.5)
    assert dec_trend.regime == MarketRegime.TREND_OUTSIDE_VA
    assert dec_trend.quote_bids is True
    assert dec_trend.quote_asks is False  # Pulls counter-trend ask quote
