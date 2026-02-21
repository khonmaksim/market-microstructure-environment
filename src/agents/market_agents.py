from src.core.structures import RequestOrder, Side, MarketType, OrderType
import math
import numpy as np


class MarketMaker:
    """Simplified Avellaneda-Stoikov style liquidity provider."""

    def __init__(
        self, 
        agent_id: int,
        sigma: float = 0.5,
        gamma: float = 0.1,
        k: float = 1.5,
        base_qty: float = 1,
        max_inv: float = 100,
    ):
        """Args:
        sigma - Market volatility estimate
        gamma - Risk aversion (higher = panic more with inventory)
        k - Order arrival intensity
        base_quantity - How much quantity to place
        """
        self.agent_id = agent_id
        self.sigma=sigma
        self.gamma=gamma
        self.k=k
        self.base_qty=base_qty
        self.max_inv=max_inv

    def step(
        self, 
        mid_price: float, 
        terminal_time: int,
        time: int,
        current_inv: float = 0, 
    ) -> list[RequestOrder]:
        """Generate symmetric quote ladders around reservation price."""
        orders = []
        
        # Inventory shifts reservation price against current position.
        reservation_price = mid_price - current_inv * self.gamma * (self.sigma ** 2) * (terminal_time - time)
        # Half-spread = risk term + liquidity term.
        spread_risk_comp = (self.gamma * (self.sigma ** 2) * (terminal_time - time)) / 2
        spread_liquidity_comp = (1 / self.gamma) * np.log(1 + (self.gamma / self.k))
        
        half_spread = spread_risk_comp + spread_liquidity_comp
        bid_price = reservation_price - half_spread
        ask_price = reservation_price + half_spread

        # Post a small ladder rather than a single quote level.
        n_orders = 5
        step_size = self.sigma

        for i in range(n_orders):
            p_bid = bid_price - (i * step_size)
            p_ask = ask_price + (i * step_size)
            
            # Skip invalid negative-price bids.
            if p_bid <= 0:
                continue

            q_bid = self.base_qty
            q_ask = self.base_qty

            # Respect inventory cap before placing each side.
            if current_inv + q_bid <= self.max_inv: 
                orders.append(RequestOrder(
                    agent_id=self.agent_id,
                    target=MarketType.LOB,
                    side=Side.BUY,
                    order_type=OrderType.LIMIT,
                    price=p_bid,
                    quantity=q_bid,
                ))
            if current_inv - q_ask >= -self.max_inv: 
                orders.append(RequestOrder(
                    agent_id=self.agent_id,
                    target=MarketType.LOB,
                    side=Side.SELL,
                    order_type=OrderType.LIMIT,
                    price=p_ask,
                    quantity=q_ask,
                ))
        return orders

class MarketTaker:
    """Stochastic aggressor flow (Poisson arrivals, lognormal sizes)."""

    def __init__(
            self, 
            agent_id: int, 
            lambda_rate: float = 0.5, 
            sigma: float = 0.7, 
            mean: float = 0.0, 
            prob_amm: float = 0.3,
            seed: int | None = None,
        ):
        """Args:
        lambda_rate - Avg orders per second (Poisson intensity).
        sigma - Volatility of order size (Log-normal).
        mean - Mean of underlying normal dist for size.
        prob_amm - Probability of routing to AMM (0.0 to 1.0).
        """
        self.agent_id = agent_id
        self.lambda_rate = lambda_rate
        self.sigma = sigma
        self.mean = mean
        self.prob_amm = prob_amm
        self.rng = np.random.default_rng(seed)

    def step(self, dt) -> list[RequestOrder]:
        """Sample and return market orders for the current step."""
        orders = []

        # Number of market orders follows Poisson(lambda_rate * dt).
        expected_events = self.lambda_rate * dt
        num_orders = self.rng.poisson(expected_events)

        for _ in range(num_orders):
            target = MarketType.AMM if self.rng.random() < self.prob_amm else MarketType.LOB
            side = self.rng.choice([Side.BUY,Side.SELL])

            # Heavy-tailed order sizes.
            qty = self.rng.lognormal(self.mean, self.sigma)
            qty = max(0.01, round(qty, 4))
            
            orders.append(RequestOrder(
                agent_id=self.agent_id,
                target=target,
                side=side,
                order_type=OrderType.MARKET,
                quantity=qty,
            ))
        
        return orders

class Insider:
    """Value-motivated trader using latent true value as signal."""

    def __init__(
        self,
        agent_id: int,
        spread_mult: float = 0.5,
        max_q_per_step: float = 10,
    ):
        self.agent_id = agent_id
        self.spread_mult = spread_mult 
        self.max_q_per_step = max_q_per_step
    
    def _sweep_levels(self, levels, side, true_value, taker_fee, spread) -> list[RequestOrder]:
        req_orders = []
        q_used = 0
        # Demand extra edge beyond fees to reduce noise trading.
        edge = spread * self.spread_mult if spread else 0.1
        for price, lvl_qty in levels:
            if side == Side.SELL:
                opposite_side = Side.BUY
                eff_price = price * (1 - taker_fee) 
                profitable = true_value < eff_price - edge
            else:
                opposite_side = Side.SELL
                eff_price = price * (1 + taker_fee)
                profitable = true_value > eff_price + edge
            if not profitable:
                break
            qty = min(lvl_qty, self.max_q_per_step - q_used)
            # First consume visible mispricing aggressively.
            req_orders.append(RequestOrder(
                agent_id=self.agent_id,
                side=side,
                target=MarketType.LOB,
                order_type=OrderType.MARKET,
                quantity=qty,
            ))
            # Then place a passive offset quote near fair value.
            price = true_value + edge if opposite_side == Side.SELL else true_value - edge
            req_orders.append(RequestOrder(
                agent_id=self.agent_id,
                side=opposite_side,
                target=MarketType.LOB,
                order_type=OrderType.LIMIT,
                price=price,
                quantity=qty,
            ))
            q_used += qty
            if q_used >= self.max_q_per_step - 1e-4:
                break
        return req_orders

    def step(
        self, 
        true_value: float, 
        spread: float,
        bid_levels: list[tuple[int, int]],
        ask_levels: list[tuple[int, int]],
        taker_fee: float = 0.0,
    ) -> list[RequestOrder]:
        """Sweep both sides when quotes deviate sufficiently from true value."""
        req_orders = []
        req_orders.extend(
            self._sweep_levels(bid_levels, Side.SELL, true_value, taker_fee, spread)
        )
        req_orders.extend(
            self._sweep_levels(ask_levels, Side.BUY, true_value, taker_fee, spread)
        )
        return req_orders

class Arbitrageur:
    """Cross-venue arbitrage between LOB top levels and AMM curve price."""

    def __init__(
        self, 
        agent_id: int, 
        edge_threshold: float = 0.01,
        max_q_per_step: float = 10,
    ):
        self.agent_id = agent_id
        self.edge_threshold = edge_threshold
        self.max_q_per_step = max_q_per_step

    def _pair_orders(self, lob_side: Side, lob_q: float, amm_side: Side, amm_q: float) -> list[RequestOrder]:
        return [
            RequestOrder(
                self.agent_id,
                lob_side,
                MarketType.LOB,
                OrderType.MARKET,
                quantity=lob_q,
            ),
            RequestOrder(
                self.agent_id,
                amm_side,
                MarketType.AMM,
                quantity=amm_q,
            ),
        ]

    def step(
        self, 
        reserve_x: float, 
        reserve_y: float, 
        k: int, 
        fee_rate: float, 
        bid_levels: list, 
        ask_levels: list
    ) -> list[RequestOrder]:
        """Create paired orders when LOB and AMM prices diverge."""
        req_orders = []
        max_q = self.max_q_per_step
        # Leg 1: sell expensive liquidity on LOB, hedge by buying on AMM.
        for bid_price, bid_qty in bid_levels:
            amm_buy_p = reserve_y / reserve_x / (1 - fee_rate)
            if bid_price <= amm_buy_p + self.edge_threshold:
                break
            
            optimal_in_y = (math.sqrt(k * bid_price) - reserve_y)
            optimal_out_x = reserve_x * optimal_in_y / (reserve_y + optimal_in_y)
            trade_x_qty = min(bid_qty, optimal_out_x, max_q)
            required_in_y = (reserve_y * trade_x_qty) / (reserve_x - trade_x_qty) / (1 - fee_rate)

            req_orders.extend(
                self._pair_orders(
                    lob_side=Side.SELL,
                    lob_q=trade_x_qty,
                    amm_side=Side.BUY,
                    amm_q=required_in_y,
                )
            )
            # Update virtual AMM state to avoid over-trading same opportunity.
            reserve_x -= trade_x_qty
            reserve_y += required_in_y
            
            max_q -= trade_x_qty 
            if bid_qty > trade_x_qty or max_q <= 1e-4:
                break

        # Leg 2: buy cheap liquidity on LOB, hedge by selling on AMM.
        for ask_price, ask_qty in ask_levels:
            amm_sell_p = reserve_y / reserve_x * (1 - fee_rate)
            if ask_price + self.edge_threshold >= amm_sell_p:
                break

            optimal_in_x = (math.sqrt(k / ask_price) - reserve_x) / (1 - fee_rate)
            trade_x_qty = min(ask_qty, optimal_in_x, max_q)
            trade_x_after_fee = trade_x_qty * (1 - fee_rate) 
            received_y = reserve_y * trade_x_after_fee / (reserve_x + trade_x_after_fee)

            req_orders.extend(
                self._pair_orders(
                    lob_side=Side.BUY,
                    lob_q=trade_x_qty,
                    amm_side=Side.SELL,
                    amm_q=trade_x_qty,
                )
            )
            # Keep virtual pool synchronized with chosen trade sizes.
            reserve_x += trade_x_qty
            reserve_y -= received_y

            max_q -= trade_x_qty 
            if ask_qty > optimal_in_x or max_q <= 1e-4:
                break

        return req_orders
