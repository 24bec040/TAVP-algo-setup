"""
Value Area & Key Daily Profile Level Engine.
Calculates daily (00:00 - 24:00 UTC) Volume Profile with bin size = 0.02% of price.
Computes POC, VAH (70%), VAL (70%), Previous Day High (PDH), and Previous Day Low (PDL).
Detects multi-level clusters (within 0.10% distance).
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class DailyLevels:
    date_str: str
    poc: float
    vah: float
    val: float
    pdh: float
    pdl: float
    clusters: List[Tuple[str, float]] = field(default_factory=list) # e.g. [("VAH+PDH", 61500.0)]
    total_volume: float = 0.0
    total_delta: float = 0.0


class VolumeProfileLevelsEngine:
    def __init__(self, bin_size_pct: float = 0.0002, value_area_pct: float = 0.70, cluster_pct: float = 0.0010):
        """
        bin_size_pct: 0.02% of price (0.0002)
        value_area_pct: 70% volume coverage
        cluster_pct: 0.10% distance threshold for level clustering
        """
        self.bin_size_pct = bin_size_pct
        self.value_area_pct = value_area_pct
        self.cluster_pct = cluster_pct

    def compute_daily_levels(self, daily_df: pd.DataFrame, date_str: str) -> Optional[DailyLevels]:
        """
        Calculates levels for one UTC day.
        Expects columns: open, high, low, close, volume, taker_buy_vol (or delta)
        """
        if daily_df.empty or len(daily_df) < 60:
            return None

        pdh = float(daily_df["high"].max())
        pdl = float(daily_df["low"].min())
        total_vol = float(daily_df["volume"].sum())

        if total_vol <= 0:
            return None

        # Mean price to determine dynamic bin size (0.02% of price)
        avg_price = float(daily_df["close"].mean())
        bin_step = max(0.5, avg_price * self.bin_size_pct)

        # Distribute volume across price bins using high-low range of each 1m bar
        price_bins: Dict[float, float] = {}
        total_delta = 0.0

        for _, row in daily_df.iterrows():
            h = float(row["high"])
            l = float(row["low"])
            v = float(row["volume"])
            
            # Signed delta
            if "delta" in row:
                d = float(row["delta"])
            elif "taker_buy_vol" in row:
                d = float(row["taker_buy_vol"]) - (v - float(row["taker_buy_vol"]))
            else:
                d = 0.0
            total_delta += d

            # Spread volume evenly across the bar's price range
            num_ticks = max(1, int(round((h - l) / bin_step)))
            vol_per_tick = v / num_ticks

            current_p = round(round(l / bin_step) * bin_step, 2)
            for _ in range(num_ticks):
                price_bins[current_p] = price_bins.get(current_p, 0.0) + vol_per_tick
                current_p = round(current_p + bin_step, 2)

        sorted_bins = sorted(price_bins.keys())
        if not sorted_bins:
            return None

        # 1. Point of Control (POC)
        poc = max(sorted_bins, key=lambda p: price_bins[p])
        poc_vol = price_bins[poc]

        # 2. Value Area (70% of total volume)
        target_va_vol = total_vol * self.value_area_pct
        current_va_vol = poc_vol
        va_prices = {poc}

        poc_idx = sorted_bins.index(poc)
        up_idx = poc_idx + 1
        down_idx = poc_idx - 1

        while current_va_vol < target_va_vol and (up_idx < len(sorted_bins) or down_idx >= 0):
            vol_up = 0.0
            if up_idx < len(sorted_bins):
                vol_up += price_bins[sorted_bins[up_idx]]
                if up_idx + 1 < len(sorted_bins):
                    vol_up += price_bins[sorted_bins[up_idx + 1]]

            vol_down = 0.0
            if down_idx >= 0:
                vol_down += price_bins[sorted_bins[down_idx]]
                if down_idx - 1 >= 0:
                    vol_down += price_bins[sorted_bins[down_idx - 1]]

            if vol_up == 0 and vol_down == 0:
                break

            if vol_up >= vol_down and up_idx < len(sorted_bins):
                va_prices.add(sorted_bins[up_idx])
                current_va_vol += price_bins[sorted_bins[up_idx]]
                up_idx += 1
                if up_idx < len(sorted_bins) and current_va_vol < target_va_vol:
                    va_prices.add(sorted_bins[up_idx])
                    current_va_vol += price_bins[sorted_bins[up_idx]]
                    up_idx += 1
            elif down_idx >= 0:
                va_prices.add(sorted_bins[down_idx])
                current_va_vol += price_bins[sorted_bins[down_idx]]
                down_idx -= 1
                if down_idx >= 0 and current_va_vol < target_va_vol:
                    va_prices.add(sorted_bins[down_idx])
                    current_va_vol += price_bins[sorted_bins[down_idx]]
                    down_idx -= 1
            else:
                if up_idx < len(sorted_bins):
                    va_prices.add(sorted_bins[up_idx])
                    current_va_vol += price_bins[sorted_bins[up_idx]]
                    up_idx += 1
                else:
                    break

        vah = max(va_prices)
        val = min(va_prices)

        # 3. Cluster Detection (levels within 0.10% of each other)
        active_named_levels = [("VAH", vah), ("VAL", val), ("PDH", pdh), ("PDL", pdl)]
        clusters = []

        for i in range(len(active_named_levels)):
            for j in range(i + 1, len(active_named_levels)):
                name_i, price_i = active_named_levels[i]
                name_j, price_j = active_named_levels[j]
                dist_pct = abs(price_i - price_j) / avg_price
                if dist_pct <= self.cluster_pct:
                    cluster_mid = (price_i + price_j) / 2.0
                    clusters.append((f"{name_i}+{name_j}", cluster_mid))

        return DailyLevels(
            date_str=date_str,
            poc=poc,
            vah=vah,
            val=val,
            pdh=pdh,
            pdl=pdl,
            clusters=clusters,
            total_volume=total_vol,
            total_delta=total_delta,
        )
