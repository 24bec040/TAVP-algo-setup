"""
Configuration and settings for Lead-Lag Microprice Maker with Profile Anchors.
Supports both Delta Exchange (Global & India) and Binance Futures.
"""

from dataclasses import dataclass, field
from typing import Optional
import os


@dataclass
class BinanceConfig:
    ws_base_url: str = "wss://fstream.binance.com"
    rest_base_url: str = "https://fapi.binance.com"
    symbol: str = "BTCUSDT"  # Binance USD-M perp
    book_ticker_stream: str = "btcusdt@bookTicker"
    depth_stream: str = "btcusdt@depth5@100ms"
    trades_stream: str = "btcusdt@trade"


@dataclass
class DeltaConfig:
    # Set use_india=True if using Delta India (india.delta.exchange)
    use_india: bool = False
    
    # Global endpoints
    global_rest_url: str = "https://api.delta.exchange"
    global_ws_url: str = "wss://socket.delta.exchange"
    
    # India endpoints
    india_rest_url: str = "https://india.delta.exchange"
    india_ws_url: str = "wss://cdn.india.delta.exchange"
    
    symbol: str = "BTCUSDT"  # Delta symbol: BTCUSDT or BTCUSD
    product_id: Optional[int] = None  # Populated dynamically or via config
    
    api_key: str = field(default_factory=lambda: os.getenv("DELTA_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.getenv("DELTA_API_SECRET", ""))
    
    # Fees (standard Delta tiers: maker is typically 0.02% or 0.015%, taker 0.05%)
    maker_fee_rate: float = 0.0002   # 0.02% (2 bps)
    taker_fee_rate: float = 0.0005   # 0.05% (5 bps)
    tick_size: float = 0.50          # Tick size for BTC perp on Delta
    contract_size: float = 0.001     # Contract multiplier or notional units

    @property
    def rest_url(self) -> str:
        return self.india_rest_url if self.use_india else self.global_rest_url

    @property
    def ws_url(self) -> str:
        return self.india_ws_url if self.use_india else self.global_ws_url


@dataclass
class FairValueConfig:
    # Lookback horizon for microprice calculation (in milliseconds)
    lookback_window_ms: int = 150       # 50ms - 500ms
    # Minimum lead-lag discrepancy (in ticks or bps) to trigger signal
    signal_threshold_bps: float = 0.5   # 0.5 bps lead-lag gap
    signal_decay_half_life_ms: float = 200.0
    weight_binance_lead: float = 0.85   # Weight assigned to leader move


@dataclass
class ToxicityConfig:
    # VPIN-style bucket configuration
    bucket_volume: float = 5.0          # BTC volume per bucket
    num_buckets: int = 20               # Rolling window of buckets
    toxicity_threshold: float = 0.65    # Above 0.65 is high toxicity / informed flow
    order_flow_imbalance_window_ms: int = 1000  # 1s rolling trade imbalance
    imbalance_halt_threshold: float = 0.75      # Skew ratio to halt quoting that side


@dataclass
class VolumeProfileConfig:
    value_area_pct: float = 0.70        # 70% standard Value Area
    tick_size: float = 0.50
    hvn_prominence: float = 0.15        # Relative prominence for High Volume Nodes
    lvn_prominence: float = 0.05        # Relative prominence for Low Volume Nodes
    profile_lookback_hours: int = 24    # Previous day / session profile window


@dataclass
class QuotingConfig:
    # Minimum profit margin over 2 * maker fee
    min_profit_margin_bps: float = 0.5  # 0.5 bps above round-trip maker fee
    # Quote offset in ticks
    base_spread_ticks: int = 2
    # Cancel and replace only if fair price moves by >= this many ticks
    cancel_drift_ticks: int = 1
    # Max queue contracts ahead before order is deemed stale/adverse
    max_queue_contracts_ahead: float = 10.0
    # Guard against abnormal Delta spread (e.g. > 10 ticks = skip quoting)
    max_allowed_spread_ticks: int = 8
    # Min top book depth (BTC) on Delta to ensure stable market
    min_top_depth_btc: float = 0.1
    # Order size per quote in BTC
    order_size_btc: float = 0.01


@dataclass
class RiskConfig:
    # Maximum net inventory notional in BTC
    max_net_position_btc: float = 0.5
    # Inventory skew coefficient (Avellaneda-Stoikov gamma)
    inventory_skew_gamma: float = 0.005
    # Time stop: after N seconds, start passive unwind
    passive_exit_timeout_sec: float = 5.0
    # Time stop: after N seconds, force aggressive exit (cross spread)
    aggressive_exit_timeout_sec: float = 15.0
    # Hard stop loss: if position moves against us by this many ticks, exit immediately
    stop_loss_ticks: int = 15
    # Daily max loss limit in USD
    max_daily_loss_usd: float = 100.0


@dataclass
class VASRConfig:
    capital_usd: float = 100.0
    risk_pct_standard: float = 0.02          # 2.0% risk ($2.00 per trade on $100 capital)
    risk_pct_high_score: float = 0.025       # 2.5% risk ($2.50 per trade if score >= 8)
    daily_loss_limit_pct: float = 0.04       # 4.0% daily loss limit ($4.00 kill switch)
    max_consecutive_losses: int = 2          # Pause after 2 consecutive losses
    max_open_positions: int = 1              # Maximum 1 open position
    max_effective_leverage: float = 3.0      # Maximum 3x effective leverage
    min_score: int = 5                       # Minimum scoring table points (5 or 6)
    time_stop_bars: int = 45                 # 45m time stop
    cancel_unfilled_bars: int = 3            # Cancel limit order after 3 bars
    target_coins: list = field(default_factory=lambda: ["BTCUSDT", "ETHUSDT", "SOLUSDT"])


@dataclass
class SystemConfig:
    binance: BinanceConfig = field(default_factory=BinanceConfig)
    delta: DeltaConfig = field(default_factory=DeltaConfig)
    fair_value: FairValueConfig = field(default_factory=FairValueConfig)
    toxicity: ToxicityConfig = field(default_factory=ToxicityConfig)
    volume_profile: VolumeProfileConfig = field(default_factory=VolumeProfileConfig)
    quoting: QuotingConfig = field(default_factory=QuotingConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    vasr: VASRConfig = field(default_factory=VASRConfig)
    data_dir: str = "data"
