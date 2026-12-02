# Lead-Lag Microprice Maker with Profile Anchors

An institutional-grade market making and statistical arbitrage system built to capture the latency and order flow lag between **Binance USD-M Futures** (the global price discovery leader) and **Delta Exchange** (the follower venue, supporting both Delta Global and Delta India).

---

## 1. System Architecture & Components

```
                                      +------------------------+
                                      | Binance Futures Feed   |
                                      | (bookTicker / trades)  |
                                      +-----------+------------+
                                                  |
                                                  v
+-----------------------+              +------------------------+
|  Delta Exchange Feed  |              |   Fair Value Engine    |
| (L2 depth / trades)   +------------->| (Leader-Follower Lead- |
+-----------+-----------+              | Lag Signal Generator)  |
            |                          +-----------+------------+
            |                                      |
            +------------+                         v
                         |             +------------------------+
                         +------------>|  Flow Toxicity Filter  |
                         |             | (VPIN & Trade Skew)    |
                         |             +-----------+------------+
                         |                         |
                         v                         v
            +------------------------+ +------------------------+
            |  Volume Profile Anchor | | Quoting Engine         |
            | (POC / VAH / VAL / HVN)|+>(Post-Only, Queue Guard,|
            +------------------------+ | Cancel-Replace Drift)  |
                                       +-----------+------------+
                                                   |
                                                   v
                                       +------------------------+
                                       | Inventory & Risk Mgr   |
                                       | (AS Skew, Time/Tick    |
                                       | Stops, Kill Switch)    |
                                       +-----------+------------+
                                                   |
                                                   v
                                       +------------------------+
                                       | Delta Order Execution  |
                                       | (REST / WebSocket API) |
                                       +------------------------+
```

### Component Details
1. **Fair Value Engine (`src/strategy/fair_value.py`)**:
   - Calculates Microprice on both venues:
     $$P_{\text{micro}} = \frac{P_{\text{bid}} \cdot Q_{\text{ask}} + P_{\text{ask}} \cdot Q_{\text{bid}}}{Q_{\text{bid}} + Q_{\text{ask}}}$$
   - Generates the high-frequency lead-lag divergence signal over rolling $50\text{ ms} - 500\text{ ms}$ windows:
     $$\text{Signal}(t) = \Delta P_{\text{micro}}^{\text{Binance}}(t, \tau) - \Delta P_{\text{micro}}^{\text{Delta}}(t, \tau)$$

2. **Flow Toxicity Filter (`src/strategy/toxicity_filter.py`)**:
   - Computes rolling **Volume-Synchronized Probability of Toxicity (VPIN)**:
     $$\text{VPIN} = \frac{\sum_{\tau=1}^N |B_\tau - S_\tau|}{N \times V}$$
   - When toxic flow is detected on one side (e.g. aggressive buyers tearing through asks), immediately widens or pulls quotes on that side to eliminate adverse selection.

3. **Volume Profile Skew Anchor (`src/strategy/volume_profile.py`)**:
   - Dynamically tracks Point of Control (POC), Value Area (VAH / VAL 70%), High Volume Nodes (HVNs), and Low Volume Nodes (LVNs).
   - **Chop Regime (near POC / HVN)**: Quote both sides tightly with minimal spread.
   - **Breakout Regime (near LVN or outside VA)**: Quote exclusively in the direction of the flow; pull or widen counter-trend quotes.

4. **Quoting Engine (`src/strategy/quoting_engine.py`)**:
   - Generates post-only limit orders at $P_{\text{fair}} \pm \text{offset}$ ensuring:
     $$\text{offset} \ge \text{Round-Trip Fee} + \text{Margin}$$
   - **Queue Priority Control**: Automatically cancels orders that drift too deep in the queue ($Q_{\text{ahead}} > Q_{\max}$) where fills are heavily adversely selected.
   - **Cancel-Replace Drift Threshold**: Suppresses cancels unless fair price has moved $\ge 1$ tick, preserving FIFO queue standing.

5. **Inventory & Risk Manager (`src/strategy/risk_manager.py`)**:
   - Hard net position limits (e.g. 0.5 – 1.0 BTC).
   - **Avellaneda-Stoikov Inventory Skewing**: Adjusts quotes dynamically based on inventory:
     $$r(s, q) = s - q \cdot \gamma \cdot \sigma^2$$
   - **Two-Stage Time Stop**: If a position is held unhedged for $> 5\text{ s}$, activates passive top-of-book unwind; if still unhedged at $> 15\text{ s}$, crosses spread aggressively (IOC).
   - **Adverse Tick Stop-Loss**: Hard stop if price moves against position by $> 15$ ticks.
   - **Global Circuit Breaker**: Daily loss kill-switch.

---

## 2. Step-by-Step Build Order

Follow this strict progression to validate edge without risking unneeded capital:

### Step 1: Dual-Feed Recorder
Record concurrent Binance Futures and Delta L2 order book ticks and trade prints, synchronized to the local nanosecond clock:
```bash
python3 scripts/run_recorder.py --binance-symbol BTCUSDT --delta-symbol BTCUSDT --duration-sec 300
```
*(Use `--use-india` to record against Delta India).*

### Step 2: Latency Benchmark
Measure exact round-trip network times (DNS, TCP, TLS, REST RTT, and WebSocket latency) from your target deployment environment (e.g., AWS EC2):
```bash
python3 scripts/run_latency_test.py
```
*(If your $p_{50}$ RTT to Delta is $> 100\text{ ms}$, lead-lag alpha will dissipate before orders land; migrate EC2 to Tokyo `ap-northeast-1` or Mumbai `ap-south-1`).*

### Step 3: Lead-Lag & Post-Fee Economic Viability Analysis
The critical gatekeeper: **Does the Binance-minus-Delta gap predict Delta's next move after fees?**
```bash
# Test against synthetic microstructure benchmark:
python3 scripts/run_lead_lag_analysis.py --synthetic --maker-fee-rate -0.00005

# Or test against recorded historical parquet data:
python3 scripts/run_lead_lag_analysis.py --data-dir data/raw --maker-fee-rate 0.0001
```
If the net edge after fees is negative, the report emits:
`VIABILITY GATE RESULT: FAILED (NO-GO / STOP) - STOP HERE BEFORE SPENDING CAPITAL.`

### Step 4: Event-Driven L2 Queue Simulator
Run full order-book matching with FIFO queue priority modeling and adverse selection tracking:
```bash
python3 scripts/run_simulation.py --events 2500 --maker-fee-rate 0.0
```
This outputs:
- Maker fill rate vs Aggressive exit rate
- Gross spread PnL vs Total fees paid
- Net realized PnL and Sharpe ratio
- **Adverse Selection Curve**: Mean post-fill price displacement at $+100\text{ms}, +250\text{ms}, +500\text{ms}, +1\text{s}, +5\text{s}$.

### Step 5: Real-Time Live Paper Trader
Run the integrated strategy in live paper trading mode against real Binance and Delta WebSocket streams:
```bash
python3 scripts/run_paper_trader.py --duration-sec 120
```

---

## 3. Fee Economics & Maker Tiers

| Delta Tier | Maker Fee | Round-Trip (2x Maker) | Feasible Strategy Mode |
| :--- | :--- | :--- | :--- |
| **Retail Tier** | 0.020% (2.0 bps) | 4.0 bps | Large lead-lag divergence only ($> 5\text{ bps}$) |
| **VIP 1-3** | 0.010% (1.0 bps) | 2.0 bps | Medium momentum moves ($> 3\text{ bps}$) |
| **Market Maker Tier** | 0.000% (0.0 bps) | 0.0 bps | Tight spread capture ($1 - 2\text{ ticks}$) |
| **MM Rebate Tier** | -0.005% (-0.5 bps) | -1.0 bps (Earns \$) | High-frequency inside-touch quoting |

---

## 4. Running Unit Tests

Run the comprehensive test suite verifying all 5 strategy components:
```bash
source .venv/bin/activate
pytest -v
```
All 14 tests pass covering microprice, lead-lag signals, VPIN flow toxicity, volume profiles, quoting drift, queue priority, risk inventory skews, time stops, and adverse tick stops.
