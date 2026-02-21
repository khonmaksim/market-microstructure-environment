# Market Microstructure Environment. Limit OrderBook and AMM.

This repository implements a compact multi-agent market simulator with:
- a limit order book (LOB),
- an optional constant-product AMM,
- scripted market participants (market maker, taker, insider, arbitrageur),
- a Gymnasium-compatible environment wrapper for RL.

The simulation is event-driven per discrete timestep and uses strict market units:
- prices are represented internally in `ticks`,
- quantities are represented internally in `lots`,

## Quick Reference

```bash
# 1) Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2) Install runtime dependencies
pip install numpy matplotlib gymnasium

# 3) Smoke diagnostics (aggregate market health)
python3 -m src.tests.smoke_test --episodes 5 --steps 500 --action 1 --seed0 0

# 4) Agent diagnostics (per-agent behavior stats)
python3 -m src.tests.test_agents --episodes 5 --steps 500 --action 1 --seed0 0

# 5) Visualize price/depth dynamics
python3 -m src.tests.plot_market_dynamics
```

## Project Layout

Core runtime code:
- `src/core/config.py` — central runtime configuration.
- `src/core/structures.py` — enums and dataclasses (`Order`, `RequestOrder`, `Trade`).
- `src/core/states.py` — lightweight immutable state containers (`LOBState`, `AgentState`).
- `src/core/units.py` — tick/lot conversion utilities and global unit setup.
- `src/core/observation.py` — feature builder for RL observations.
- `src/agents/market_agents.py` — scripted agents: MM, taker, insider, arbitrageur.
- `src/envs/lob_env.py` — limit order book matching engine.
- `src/envs/amm_env.py` — constant-product AMM (`x*y=k`) execution model.
- `src/execution/order_assembler.py` — validates request orders and converts to executable orders.
- `src/execution/clearing_house.py` — maintains agent balances and applies trade settlements.
- `src/envs/market_engine.py` — orchestrates all agents/venues and advances simulation state.
- `src/envs/market_making_env.py` — Gymnasium wrapper around `MarketEngine`.

Diagnostics and analysis scripts:
- `src/tests/smoke_test.py` — aggregate health metrics across episodes.
- `src/tests/test_agents.py` — per-agent behavior diagnostics.
- `src/tests/plot_market_dynamics.py` — time-series visualization of mid/true price and depth levels.

## Quick Start

### 1) Run a baseline smoke check

```bash
python3 -m src.tests.smoke_test --episodes 5 --steps 500 --action 1 --seed0 0
```

### 2) Inspect per-agent behavior

```bash
python3 -m src.tests.test_agents --episodes 5 --steps 500 --action 1 --seed0 0
```

### 3) Plot market dynamics

```bash
python3 -m src.tests.plot_market_dynamics
```

## Configuration

All defaults are in `src/core/config.py` under `CONFIG`:

- `engine`: global simulation parameters.
- `lob`: LOB fee parameters.
- `amm`: AMM initialization and fee.
- `observation`: feature normalization/clipping parameters.
- `agents`: parameter blocks for each scripted agent.

Important `engine` fields:
- `terminal_time`: episode length in steps.
- `tick_size`, `lot_size`: global unit scales.
- `true_value0`: initial latent value.
- `drift`, `sigma`, `jump_lambda`, `jump_mean`, `jump_std`: jump-diffusion latent value process.

Important MM quote lifecycle controls (in `agents.market_maker`):
- `quote_ttl_steps`
- `max_quotes_per_side`
- `max_distance_spreads`

Important insider passive quote controls (in `agents.insider`):
- `passive_quote_ttl_steps`
- `max_passive_quotes_per_side`
- `max_passive_distance_spreads`

## Architecture and Data Flow

Per step (`src/envs/market_engine.py`):
1. Optionally decode RL action into LOB quote requests (RL mode only).
2. Evaluate mark-to-market PnL before trading.
3. Prune stale/far/excess passive quotes for MM and insider.
4. Collect request orders from arbitrageur, MM, market taker, insider.
5. Convert requests to executable orders (`OrderAssembler`).
6. Route each order to LOB or AMM.
7. Settle resulting trades in `ClearingHouse`.
8. Evolve latent `true_value`.
9. Build observation and reward.

### Market venues

#### LOB (`src/envs/lob_env.py`)
- Price-time priority via heaps:
  - bids stored as max-heap through negative ticks.
  - asks stored as min-heap.
- Supports market and limit orders.
- Tracks active orders by agent and trade tape (`maxlen=20`).
- Cancels are lazy-cleaned from heaps and compacted when canceled share is large.

#### AMM (`src/envs/amm_env.py`)
- Constant-product pool initialized by `reserve_mult` and `true_value0`.
- Applies AMM fee on input.
- Returns one `Trade` per swap (wrapped in list).

## Units and Conventions

Defined in `src/core/units.py`:
- `ticks_to_price(ticks) = ticks * tick_size`
- `lots_to_qty(lots) = lots * lot_size`
- `price_to_ticks(...)` uses side-aware floor/ceil rounding.
- `qty_to_lots(...)` floors quantity to integer lots.

`OrderAssembler` (`src/execution/order_assembler.py`) enforces positivity and required fields:
- LOB limit order requires `price` or `ticks`.
- LOB order requires `quantity` or `lots`.
- AMM orders use `quantity` directly.

## Scripted Agents

Implemented in `src/agents/market_agents.py`.

### MarketMaker
- Uses a simplified Avellaneda-Stoikov style reservation price and spread.
- Posts a 5-level ladder around reservation price.
- Respects `max_inv` bound when deciding side placements.

### MarketTaker
- Generates Poisson number of market orders each step.
- Side sampled uniformly.
- Size sampled from lognormal.
- Routes to AMM with probability `prob_amm`, else LOB.

### Insider
- Sweeps profitable LOB levels relative to latent `true_value`.
- Posts passive opposite-side limits to recycle inventory.
- Per-step aggressiveness limited by `max_q_per_step`.

### Arbitrageur
- Detects LOB vs AMM price discrepancies.
- Submits paired LOB/AMM orders to close gaps.
- Per-step quantity bounded by `max_q_per_step`.

## `MarketEngine` API

`src/envs/market_engine.py`

### Constructor

```python
MarketEngine(
    terminal_time=..., tick_size=..., lot_size=..., true_value0=...,
    damping_factor=..., drift=..., sigma=..., jump_lambda=..., jump_mean=..., jump_std=...,
)
```

### `reset`

```python
obs, info = engine.reset(seed: int | None = None, is_rl: bool = False)
```

- Initializes agents, venues, and balances.
- Returns observation dict:
  - `obs["agent"]`: shape `(4,)`, `float32`
  - `obs["market"]`: shape `(6,)`, `float32`
- `info` includes `time` and `true_value`.
- If `is_rl=False`, observed/controlled agent is the built-in market maker.
- If `is_rl=True`, a dedicated RL agent id is created and used for action decoding/reward.

### `step`

```python
obs, reward, terminated, truncated, info = engine.step(action: int, dt: int = 1)
```

Notes:
- Action space is `Discrete(10)` (decoded in `_decode_action`).
- In non-RL mode (`is_rl=False`), action is ignored because control remains with scripted MM.
- In RL mode, actions map to asymmetric/symmetric quote distances or liquidation.

## Gymnasium Wrapper

`src/envs/market_making_env.py` provides:
- `action_space = spaces.Discrete(10)`
- `observation_space = spaces.Dict({"agent": Box(4), "market": Box(6)})`

`reset(seed=...)` calls `engine.reset(..., is_rl=True)` so action controls the dedicated RL agent.

Example:

```python
from src.core.config import CONFIG
from src.envs.market_engine import MarketEngine
from src.envs.market_making_env import MarketMakingEnv

engine = MarketEngine(**CONFIG["engine"])
env = MarketMakingEnv(engine)
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(1)
```

## Observation Features

Built in `src/core/observation.py`.

`agent` (4):
1. normalized inventory
2. normalized active bid quote distance
3. normalized active ask quote distance
4. normalized time remaining

`market` (6):
1. spread / spread EMA
2. normalized mid move (by EWMA vol)
3. queue imbalance
4. signed recent trade volume
5. current vol / reference vol
6. normalized RSI

If book/quotes are missing, a safe fallback vector is emitted.

## Settlement and Balances

Handled by `src/execution/clearing_house.py`:
- Each agent has balances:
  - `X`: inventory asset
  - `Y`: cash/quote asset
- LOB settlement updates maker and taker balances symmetrically.
- AMM settlement updates taker balances based on swap direction and `amount_out`.

Mark-to-market valuation:

```python
position_value = cash + inventory * mid_price
```

## Diagnostics and Testing

### `src/tests/smoke_test.py`
- Episode-level aggregate metrics:
  - execution ratio, liquidity uptime, spread stats, depth stats,
  - observation validity,
  - final cash/inventory.

CLI:

```bash
python3 -m src.tests.smoke_test --episodes 10 --steps 200 --action 1 --seed0 0
```

### `src/tests/test_agents.py`
- More detailed per-agent behavior report:
  - market/limit share, buy/sell share,
  - fill ratio, taker share, quote distance,
  - inventory and PnL summaries.

CLI:

```bash
python3 -m src.tests.test_agents --episodes 5 --steps 300 --action 1 --seed0 0
```

### `src/tests/plot_market_dynamics.py`
- Produces a two-panel figure:
  - mid/true/best bid/best ask,
  - top-depth level trajectories and depth-weighted markers.

## Common Workflows

### Non-RL market simulation

```python
from src.core.config import CONFIG
from src.envs.market_engine import MarketEngine

engine = MarketEngine(**CONFIG["engine"])
obs, info = engine.reset(seed=42, is_rl=False)
for _ in range(1000):
    obs, reward, terminated, truncated, info = engine.step(action=1)  # action ignored in non-RL mode
    if terminated or truncated:
        break
```

### RL-controlled simulation

```python
from src.core.config import CONFIG
from src.envs.market_engine import MarketEngine

engine = MarketEngine(**CONFIG["engine"])
obs, info = engine.reset(seed=42, is_rl=True)
for _ in range(1000):
    action = 1  # replace with policy output in [0..9]
    obs, reward, terminated, truncated, info = engine.step(action=action)
    if terminated or truncated:
        break
```

## Known Caveats

- `CONFIG` is a mutable global dictionary. If you do in-memory parameter sweeps, restore defaults between runs.
- Unit consistency matters:
  - some APIs return ticks/lots, others return price/quantity depending on flags.


## File-by-File Summary

- `src/core/config.py`: central tuning knobs for engine, agents, observation.
- `src/core/structures.py`: canonical enums and dataclasses used across all modules.
- `src/core/states.py`: compact containers passed into observation builder.
- `src/core/units.py`: conversion helpers and global tick/lot setup.
- `src/core/observation.py`: deterministic feature engineering and clipping logs.
- `src/agents/market_agents.py`: all scripted agent policies used by engine.
- `src/envs/lob_env.py`: order matching, queue management, active order bookkeeping.
- `src/envs/amm_env.py`: AMM pricing/execution and trade generation.
- `src/execution/order_assembler.py`: request validation + conversion to executable orders.
- `src/execution/clearing_house.py`: post-trade accounting and mark-to-market valuation.
- `src/envs/market_engine.py`: simulation coordinator and reward/observation loop.
- `src/envs/market_making_env.py`: Gymnasium adapter for RL pipelines.
- `src/tests/smoke_test.py`: aggregate sanity and tuning diagnostics.
- `src/tests/test_agents.py`: role-specific behavior diagnostics.
- `src/tests/plot_market_dynamics.py`: market microstructure visualization.
- `artefacts/noise_trader.py`, `artefacts/arbitraguer.py`: legacy/experimental utilities.
