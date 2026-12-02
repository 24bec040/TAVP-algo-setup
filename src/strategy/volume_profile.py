"""
Volume Profile as a Skew Anchor.
Calculates Point of Control (POC), Value Area High (VAH), Value Area Low (VAL),
High Volume Nodes (HVN) and Low Volume Nodes (LVN).
Sets quoting bias:
- Near HVN / POC: price tends to chop -> quote both sides tightly.
- Near LVN / outside value with aligned delta: price moves fast -> quote only in flow direction.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple
import math


class MarketRegime(Enum):
    CHOP_POC_HVN = "CHOP_POC_HVN"        # Inside Value Area, near HVN/POC -> tight two-sided quoting
    TREND_OUTSIDE_VA = "TREND_OUTSIDE_VA" # Beyond Value Area -> fast flow, trend quoting
    LVN_BREAKOUT = "LVN_BREAKOUT"        # Inside Low Volume Node pocket -> fast traversal


@dataclass
class ProfileLevels:
    poc: float              # Point of Control (highest volume price)
    vah: float              # Value Area High
    val: float              # Value Area Low
    hvns: List[float]       # High Volume Nodes
    lvns: List[float]       # Low Volume Nodes
    total_volume: float
    total_delta: float      # Net aggressive buy - sell delta across profile


@dataclass
class ProfileAnchorDecision:
    regime: MarketRegime
    quote_bids: bool
    quote_asks: bool
    bid_spread_multiplier: float  # Multiplier to widen or tighten bids (1.0 = normal)
    ask_spread_multiplier: float  # Multiplier to widen or tighten asks (1.0 = normal)
    bias_direction: int           # +1 bullish skew, -1 bearish skew, 0 neutral


class VolumeProfileAnchor:
    def __init__(
        self,
        tick_size: float = 0.50,
        value_area_pct: float = 0.70,
        hvn_prominence: float = 0.15,
        lvn_prominence: float = 0.05,
    ):
        self.tick_size = tick_size
        self.value_area_pct = value_area_pct
        self.hvn_prominence = hvn_prominence
        self.lvn_prominence = lvn_prominence

        # Price tick -> volume
        self.price_volume: Dict[float, float] = {}
        # Price tick -> signed delta (aggressive buy - aggressive sell)
        self.price_delta: Dict[float, float] = {}

        self.cached_levels: Optional[ProfileLevels] = None

    def _round_to_tick(self, price: float) -> float:
        return round(round(price / self.tick_size) * self.tick_size, 4)

    def add_trade(self, price: float, qty: float, is_buyer_maker: bool) -> None:
        """
        Record a trade into the volume profile.
        is_buyer_maker = True -> Aggressive seller (-qty)
        is_buyer_maker = False -> Aggressive buyer (+qty)
        """
        p_tick = self._round_to_tick(price)
        self.price_volume[p_tick] = self.price_volume.get(p_tick, 0.0) + qty

        signed_qty = -qty if is_buyer_maker else qty
        self.price_delta[p_tick] = self.price_delta.get(p_tick, 0.0) + signed_qty

        # Invalidate cache
        self.cached_levels = None

    def calculate_levels(self) -> ProfileLevels:
        """
        Calculates POC, VAH, VAL, HVNs, and LVNs.
        """
        if not self.price_volume:
            return ProfileLevels(
                poc=0.0, vah=0.0, val=0.0, hvns=[], lvns=[], total_volume=0.0, total_delta=0.0
            )

        sorted_prices = sorted(self.price_volume.keys())
        total_volume = sum(self.price_volume.values())
        total_delta = sum(self.price_delta.values())

        # 1. Point of Control (POC): Price with maximum volume
        poc_price = max(self.price_volume.keys(), key=lambda p: self.price_volume[p])
        poc_volume = self.price_volume[poc_price]

        # 2. Value Area Calculation (70% of total volume around POC)
        target_va_vol = total_volume * self.value_area_pct
        current_va_vol = poc_volume

        poc_idx = sorted_prices.index(poc_price)
        up_idx = poc_idx + 1
        down_idx = poc_idx - 1

        va_prices = {poc_price}

        while current_va_vol < target_va_vol:
            # Check 2 steps above and below standard market profile rule
            vol_above = 0.0
            if up_idx < len(sorted_prices):
                vol_above += self.price_volume[sorted_prices[up_idx]]
                if up_idx + 1 < len(sorted_prices):
                    vol_above += self.price_volume[sorted_prices[up_idx + 1]]

            vol_below = 0.0
            if down_idx >= 0:
                vol_below += self.price_volume[sorted_prices[down_idx]]
                if down_idx - 1 >= 0:
                    vol_below += self.price_volume[sorted_prices[down_idx - 1]]

            if vol_above == 0.0 and vol_below == 0.0:
                break

            if vol_above >= vol_below and up_idx < len(sorted_prices):
                va_prices.add(sorted_prices[up_idx])
                current_va_vol += self.price_volume[sorted_prices[up_idx]]
                up_idx += 1
                if up_idx < len(sorted_prices) and current_va_vol < target_va_vol:
                    va_prices.add(sorted_prices[up_idx])
                    current_va_vol += self.price_volume[sorted_prices[up_idx]]
                    up_idx += 1
            elif down_idx >= 0:
                va_prices.add(sorted_prices[down_idx])
                current_va_vol += self.price_volume[sorted_prices[down_idx]]
                down_idx -= 1
                if down_idx >= 0 and current_va_vol < target_va_vol:
                    va_prices.add(sorted_prices[down_idx])
                    current_va_vol += self.price_volume[sorted_prices[down_idx]]
                    down_idx -= 1
            else:
                if up_idx < len(sorted_prices):
                    va_prices.add(sorted_prices[up_idx])
                    current_va_vol += self.price_volume[sorted_prices[up_idx]]
                    up_idx += 1
                else:
                    break

        val = min(va_prices)
        vah = max(va_prices)

        # 3. High Volume Nodes (HVNs) and Low Volume Nodes (LVNs)
        hvns = []
        lvns = []
        avg_vol = total_volume / len(sorted_prices) if sorted_prices else 1.0

        for i, p in enumerate(sorted_prices):
            v = self.price_volume[p]
            # Simple local peak / trough detection with prominence
            is_local_max = True
            is_local_min = True

            look_range = 3  # +/- 3 ticks
            for offset in range(-look_range, look_range + 1):
                if offset == 0:
                    continue
                neighbor_idx = i + offset
                if 0 <= neighbor_idx < len(sorted_prices):
                    neighbor_v = self.price_volume[sorted_prices[neighbor_idx]]
                    if neighbor_v >= v:
                        is_local_max = False
                    if neighbor_v <= v:
                        is_local_min = False

            if is_local_max and v > avg_vol * (1.0 + self.hvn_prominence):
                hvns.append(p)
            elif is_local_min and v < avg_vol * (1.0 - self.lvn_prominence):
                lvns.append(p)

        levels = ProfileLevels(
            poc=poc_price,
            vah=vah,
            val=val,
            hvns=hvns,
            lvns=lvns,
            total_volume=total_volume,
            total_delta=total_delta,
        )
        self.cached_levels = levels
        return levels

    def evaluate_anchor(
        self, current_price: float, flow_imbalance: float = 0.0
    ) -> ProfileAnchorDecision:
        """
        Determines quoting bias based on current price relative to Volume Profile:
        1. Near HVN or POC: Price chops -> quote both sides tightly (tight spread).
        2. Near LVN or outside VA: Price moves fast -> quote only in direction of flow,
           widen or pull quotes on the counter-flow side.
        """
        levels = self.cached_levels or self.calculate_levels()

        if levels.total_volume <= 0:
            # Cold start: neutral tight quoting
            return ProfileAnchorDecision(
                regime=MarketRegime.CHOP_POC_HVN,
                quote_bids=True,
                quote_asks=True,
                bid_spread_multiplier=1.0,
                ask_spread_multiplier=1.0,
                bias_direction=0,
            )

        # Distance to POC in ticks
        dist_poc_ticks = abs(current_price - levels.poc) / self.tick_size

        # Check if near an HVN
        near_hvn = any(abs(current_price - hvn) <= 2 * self.tick_size for hvn in levels.hvns)
        near_lvn = any(abs(current_price - lvn) <= 2 * self.tick_size for lvn in levels.lvns)

        # Inside Value Area
        inside_va = (levels.val <= current_price <= levels.vah)

        if inside_va and (dist_poc_ticks <= 4 or near_hvn):
            # CHOP REGIME: High liquidity, price consolidation
            # Quote both sides tightly with 1.0x spread
            return ProfileAnchorDecision(
                regime=MarketRegime.CHOP_POC_HVN,
                quote_bids=True,
                quote_asks=True,
                bid_spread_multiplier=1.0,
                ask_spread_multiplier=1.0,
                bias_direction=0,
            )

        elif near_lvn:
            # LVN REGIME: Fast price pocket. Price does not linger in LVN.
            # If flow has directional delta, quote exclusively with the breakout
            if flow_imbalance > 0.2:
                # Bullish breakout through LVN: join bids, pull asks
                return ProfileAnchorDecision(
                    regime=MarketRegime.LVN_BREAKOUT,
                    quote_bids=True,
                    quote_asks=False,
                    bid_spread_multiplier=1.0,
                    ask_spread_multiplier=2.5,
                    bias_direction=1,
                )
            elif flow_imbalance < -0.2:
                # Bearish breakdown through LVN: join asks, pull bids
                return ProfileAnchorDecision(
                    regime=MarketRegime.LVN_BREAKOUT,
                    quote_bids=False,
                    quote_asks=True,
                    bid_spread_multiplier=2.5,
                    ask_spread_multiplier=1.0,
                    bias_direction=-1,
                )
            else:
                # LVN without strong delta: widen both sides to avoid slippage
                return ProfileAnchorDecision(
                    regime=MarketRegime.LVN_BREAKOUT,
                    quote_bids=True,
                    quote_asks=True,
                    bid_spread_multiplier=1.8,
                    ask_spread_multiplier=1.8,
                    bias_direction=0,
                )

        else:
            # TREND OUTSIDE VA: Price is discovering new value outside yesterday's range
            if current_price > levels.vah:
                # Above VAH: Bullish expansion
                if flow_imbalance >= 0:
                    return ProfileAnchorDecision(
                        regime=MarketRegime.TREND_OUTSIDE_VA,
                        quote_bids=True,
                        quote_asks=False,  # Don't short a runaway bull expansion
                        bid_spread_multiplier=1.0,
                        ask_spread_multiplier=3.0,
                        bias_direction=1,
                    )
                else:
                    # Counter-trend push back into VA
                    return ProfileAnchorDecision(
                        regime=MarketRegime.TREND_OUTSIDE_VA,
                        quote_bids=True,
                        quote_asks=True,
                        bid_spread_multiplier=1.5,
                        ask_spread_multiplier=1.2,
                        bias_direction=0,
                    )
            else:
                # Below VAL: Bearish expansion
                if flow_imbalance <= 0:
                    return ProfileAnchorDecision(
                        regime=MarketRegime.TREND_OUTSIDE_VA,
                        quote_bids=False,  # Don't catch a falling knife
                        quote_asks=True,
                        bid_spread_multiplier=3.0,
                        ask_spread_multiplier=1.0,
                        bias_direction=-1,
                    )
                else:
                    return ProfileAnchorDecision(
                        regime=MarketRegime.TREND_OUTSIDE_VA,
                        quote_bids=True,
                        quote_asks=True,
                        bid_spread_multiplier=1.2,
                        ask_spread_multiplier=1.5,
                        bias_direction=0,
                    )
