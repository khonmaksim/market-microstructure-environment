import numpy as np
import math

from src.core.config import CONFIG
from src.core.structures import Side, OrderType, RequestOrder, MarketType
from src.core.units import configure_units, price_to_ticks
from src.core.states import AgentState
from src.core.observation import ObservationBuilder
from src.agents.market_agents import MarketMaker, MarketTaker, Insider, Arbitrageur
from src.execution.order_assembler import OrderAssembler
from src.execution.clearing_house import ClearingHouse
from src.envs.lob_env import LOB
from src.envs.amm_env import AMM


class MarketEngine:
    """Main simulation executor.

    Owns all agents/venues, advances time, routes orders, settles trades, and
    produces observation/reward tuples compatible with Gym-style loops.
    """

    def __init__(
        self, 
        terminal_time: float = 10_000, 
        tick_size: float = 0.01, 
        lot_size: float = 0.001, 
        true_value0: float = 100,
        damping_factor: float = 0.05,

        drift: float = 0.0,
        sigma: float = 0.0,
        jump_lambda: float = 0.0,
        jump_mean: float = 0.0,
        jump_std: float = 1.0,
    ):
        # Tick/lot sizes are process-wide and must be configured once up front.
        self.terminal_time = terminal_time
        configure_units(tick_size, lot_size)
        self.true_value0 = true_value0
        self.damping_factor = damping_factor

        # Latent true-value process parameters (jump diffusion).
        self.drift = drift
        self.sigma = sigma
        self.jump_lambda = jump_lambda
        self.jump_mean = jump_mean
        self.jump_std = jump_std

        self.agent_id = 0
        self.order_id = 0

    def _decode_action(self, action: int, agent_id: int):
        """Map discrete RL actions to a pair of LOB quotes or liquidation."""
        if action < 5:
            b_control_p = a_control_p = action + 1
        elif action == 5:
            b_control_p = 3
            a_control_p = 1
        elif action == 6:
            b_control_p = 1
            a_control_p = 3
        elif action == 7:
            b_control_p = 5
            a_control_p = 2
        elif action == 8:
            b_control_p = 2
            a_control_p = 5
        else:
            # Action 9: flatten inventory with a market order.
            lots=self.clearing_house.get_agent_inv(agent_id, in_lots=True)
            if lots == 0:
                return []
            side = Side.BUY if lots < 0 else Side.SELL
            return [RequestOrder(
                agent_id=agent_id,
                side=side,
                target=MarketType.LOB,
                order_type=OrderType.MARKET,
                lots=abs(lots),
            )]
        mid = self._mid_price(in_ticks=True)
        if self.obs_builder.spread_ema is not None:
            scale = self.obs_builder.spread_ema
        elif self.lob.get_spread(in_ticks=True) is not None:
            scale = self.lob.get_spread(in_ticks=True)
        else:
            scale = 1
        # Re-quote from scratch for the controlled RL agent.
        for oid in list(self.lob.active_by_agent[agent_id][Side.BUY]) + list(self.lob.active_by_agent[agent_id][Side.SELL]):
            self.lob.cancel(oid)
        b_ticks = math.floor(mid - max(1, 0.5 * scale * b_control_p))
        a_ticks = math.ceil(mid + max(1, 0.5 * scale * a_control_p))
        return [RequestOrder(agent_id, Side.BUY, MarketType.LOB, OrderType.LIMIT, ticks=b_ticks, lots=1),     
                RequestOrder(agent_id, Side.SELL, MarketType.LOB, OrderType.LIMIT, ticks=a_ticks, lots=1)]

    def _build_quote_policy(self, ttl_steps, max_quotes_per_side, max_distance_spreads):
        """Convert raw config into nullable pruning policy fields."""
        policy = {
            "ttl_steps": ttl_steps,
            "max_quotes_per_side": max_quotes_per_side,
            "max_distance_spreads": max_distance_spreads,
        }
        for key in ["ttl_steps", "max_quotes_per_side", "max_distance_spreads"]:
            value = policy[key]
            if value is None:
                continue
            if value <= 0:
                policy[key] = None
        return policy

    def _manage_resting_quotes(self, mid_price: float) -> None:
        """Apply passive-quote hygiene rules before new orders are generated."""
        spread_ref = self.obs_builder.spread_ema
        if spread_ref is None:
            spread_ref = self.lob.get_spread(in_ticks=True)
        spread_ref = max(1.0, float(spread_ref) if spread_ref is not None else 2.0)
        ref_ticks = price_to_ticks(mid_price)

        self._prune_agent_quotes(
            agent_id=self.market_maker.agent_id,
            policy=self.mm_quote_policy,
            ref_ticks=ref_ticks,
            spread_ref=spread_ref,
        )
        self._prune_agent_quotes(
            agent_id=self.insider.agent_id,
            policy=self.insider_quote_policy,
            ref_ticks=ref_ticks,
            spread_ref=spread_ref,
        )

    def _prune_agent_quotes(self, agent_id: int, policy: dict, ref_ticks: int, spread_ref: float) -> None:
        """Cancel stale/far quotes and cap outstanding quote count per side."""
        if not policy:
            return

        active = self.lob.get_active(agent_id)
        max_dist_spreads = policy.get("max_distance_spreads")
        max_dist_ticks = None
        if max_dist_spreads is not None:
            max_dist_ticks = int(math.ceil(max_dist_spreads * spread_ref))
        max_quotes = policy.get("max_quotes_per_side")
        ttl_steps = policy.get("ttl_steps")

        for orders in (active["bids"], active["asks"]):
            to_cancel = set()
            for order in orders:
                age = self.time - order.timestamp
                if ttl_steps is not None and age >= ttl_steps:
                    to_cancel.add(order.order_id)
                    continue
                if max_dist_ticks is not None and abs(order.ticks - ref_ticks) > max_dist_ticks:
                    to_cancel.add(order.order_id)

            remaining = [o for o in orders if o.order_id not in to_cancel]
            if max_quotes is not None and len(remaining) > max_quotes:
                # Keep quotes closest to current reference, break ties by recency.
                ranked = sorted(
                    remaining,
                    key=lambda o: (abs(o.ticks - ref_ticks), -o.timestamp, o.order_id),
                )
                keep_ids = {o.order_id for o in ranked[:max_quotes]}
                for order in remaining:
                    if order.order_id not in keep_ids:
                        to_cancel.add(order.order_id)

            for oid in to_cancel:
                self.lob.cancel(oid)

    def _build_obs(self, agent_id: int):
        lob_state = self.lob.get_state(depth=5, in_ticks=True)
        agent_state = self._get_agent_state(agent_id)
        obs = self.obs_builder.update(lob_state, agent_state, self.terminal_time, self.time)
        return {
            'agent': np.array(obs['agent'], dtype=np.float32),
            'market': np.array(obs['market'], dtype=np.float32),
        }

    def _execute_req_orders(self, req_orders: list) -> list:
        """Assemble request orders, route them to venues, and collect trades."""
        all_trades = []
        for req in req_orders:
            order = self.order_assembler.assemble(req, self._next_order_id(), self.time)
            if order.target == MarketType.LOB:
                trades = self.lob.add_order(order)
            else:
                trades = self.amm.swap(order)
            if trades:
                self.clearing_house.handle(trades)
                all_trades.extend(trades)
        return all_trades 


    def _evolve_true_value(self, dt: float) -> float:
        """Advance latent fair value by drift + diffusion + compound Poisson jumps."""
        dV = self.drift * dt
        # Sigma=0 reduces to jump process with drift.
        if self.sigma > 0:
            dV += self.sigma * np.sqrt(dt) * self.rng.standard_normal()

        n_jumps = self.rng.poisson(self.jump_lambda * dt)
        if n_jumps > 0:
            dV += self.rng.normal(self.jump_mean, self.jump_std, size=n_jumps).sum()
        self.true_value += dV

    def _mid_price(self, in_ticks=False):
        mid = self.lob.get_mid(in_ticks)
        true_v = price_to_ticks(self.true_value) if in_ticks else self.true_value
        return mid if mid is not None else true_v

    def _next_agent_id(self) -> int:
        id = self.agent_id
        self.agent_id += 1
        return id
    
    def _next_order_id(self) -> int:
        oid = self.order_id
        self.order_id += 1
        return oid

    def _get_agent_state(self, agent_id) -> AgentState:
        inventory =  self.clearing_house.get_agent_inv(agent_id, in_lots=True)
        active_orders = self.lob.get_active(agent_id)
        return AgentState(
            inventory,
            active_orders['bids'],
            active_orders['asks'],
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        is_rl: bool = False,
    ):
        """Initialize a fresh episode.

        `is_rl=False`: observed/controlled agent is the scripted market maker.
        `is_rl=True`: a dedicated RL agent id is created and controlled by action.
        """
        self.rng = np.random.default_rng(seed)
 
        # Episode-local counters/state.
        self.time = 0
        self.agent_id = 0 
        self.order_id = 0 
        self.true_value = self.true_value0 
        cfg = CONFIG

        # Extract quote-hygiene knobs before constructing agent classes.
        mm_cfg = dict(cfg["agents"]["market_maker"])
        insider_cfg = dict(cfg["agents"]["insider"])
        self.mm_quote_policy = self._build_quote_policy(
            ttl_steps=mm_cfg.pop("quote_ttl_steps", 180),
            max_quotes_per_side=mm_cfg.pop("max_quotes_per_side", 120),
            max_distance_spreads=mm_cfg.pop("max_distance_spreads", 12.0),
        )
        self.insider_quote_policy = self._build_quote_policy(
            ttl_steps=insider_cfg.pop("passive_quote_ttl_steps", 90),
            max_quotes_per_side=insider_cfg.pop("max_passive_quotes_per_side", 60),
            max_distance_spreads=insider_cfg.pop("max_passive_distance_spreads", 8.0),
        )

        # Agent ensemble used throughout the episode.
        self.market_maker = MarketMaker(agent_id=self._next_agent_id(), **mm_cfg)
        self.market_taker = MarketTaker(agent_id=self._next_agent_id(), seed=seed, **cfg["agents"]["market_taker"])
        self.arbitrageur = Arbitrageur(agent_id=self._next_agent_id(), **cfg["agents"]["arbitrageur"])
        self.insider = Insider(agent_id=self._next_agent_id(), **insider_cfg)

        # In RL mode we expose control for a separate agent account.
        self.obs_agent_id = self._next_agent_id() if is_rl else self.market_maker.agent_id

        # Fresh venue/state objects per episode.
        self.lob = LOB(**cfg["lob"])
        self.amm = AMM(true_val=self.true_value0, **cfg["amm"])
        self.clearing_house = ClearingHouse()
        self.obs_builder = ObservationBuilder(**cfg["observation"])
        self.order_assembler = OrderAssembler()

        # Register all known agent ids with zero balances.
        for aid in range(self.agent_id):
            self.clearing_house.add_agent(
                agent_id=aid,
            )

        # Return initial observation for the controlled agent.
        obs = self._build_obs(self.obs_agent_id)
        info = {"time": self.time, "true_value": self.true_value}
        return obs, info


    def step(self, action: int, dt: int = 1):
        """Advance simulation by one step and return Gym-style transition tuple."""
        req_orders = []
        if self.obs_agent_id != self.market_maker.agent_id:
            # RL actions are used only when a dedicated RL agent is active.
            rl_orders = self._decode_action(action, self.obs_agent_id)
            req_orders.extend(rl_orders)
        
        # Reward is mark-to-market delta with inventory damping term.
        mid = self._mid_price(in_ticks=False)
        pnl_before = self.clearing_house.eval_position(self.obs_agent_id, mid)

        # Prune stale passive quotes before generating new flow.
        self._manage_resting_quotes(mid)
        
        # Generate exogenous/synthetic order flow.
        req_orders.extend(
            self.arbitrageur.step(
                self.amm.reserve_x, 
                self.amm.reserve_y, 
                self.amm.k, 
                self.amm.fee_rate,
                self.lob.get_levels(Side.BUY),
                self.lob.get_levels(Side.SELL),
            )
        )

        mm_inv = self.clearing_house.get_agent_inv(self.market_maker.agent_id, in_lots=False)
        req_orders.extend(
            self.market_maker.step(
                mid,
                self.terminal_time,
                self.time,
                current_inv=mm_inv,
            )
        )
        req_orders.extend(self.market_taker.step(dt))
        req_orders.extend(
            self.insider.step(
                self.true_value, 
                self.lob.get_spread(in_ticks=False),
                self.lob.get_levels(Side.BUY, depth=15, pad=False, in_ticks_lots=False), 
                self.lob.get_levels(Side.SELL, depth=15, pad=False, in_ticks_lots=False), 
                taker_fee=self.lob.taker_fee,
            )
        )
        
        # Execute and settle all generated requests.
        exec_trades = self._execute_req_orders(req_orders)
        self.time += dt
        self._evolve_true_value(dt)

        mid_after = self._mid_price(in_ticks=False)
        pnl_after = self.clearing_house.eval_position(self.obs_agent_id, mid_after)
        reward = self.reward(self.obs_agent_id, pnl_after-pnl_before, mid_after - mid)

        terminated = self.time >= self.terminal_time
        truncated = False

        obs = self._build_obs(self.obs_agent_id)
        info = {
            "time": self.time,
            "n_req_orders": len(req_orders),
            "n_trades": len(exec_trades),
            "pnl": None,
        }
        return obs, reward, terminated, truncated, info
    
    def reward(self, agent_id: int, pnl: float, mid_move: float):
        inv = self.clearing_house.get_agent_inv(agent_id)
        return pnl + (1 - self.damping_factor) * inv * mid_move 
