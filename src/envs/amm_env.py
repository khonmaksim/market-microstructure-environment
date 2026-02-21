from dataclasses import dataclass
from collections import deque
from src.core.structures import *

@dataclass
class AMM:
    """Constant-product AMM (x*y=k) with fee-on-input execution."""

    def __init__(self, true_val, reserve_mult, fee_rate: float = 0.0003):
        # Initialize pool around `true_val` so starting marginal price is realistic.
        self.reserve_x = reserve_mult
        self.reserve_y =  true_val * reserve_mult
        self.fee_rate = fee_rate
        self.k = self.reserve_x * self.reserve_y
        # Recent AMM trades: (effective_price, traded_x_volume, side)
        self.tape = deque([(0,0,0)] * 20, maxlen=20)

    def get_price_x(self):
        # Marginal pool price of X quoted in Y.
        return float(self.reserve_y / self.reserve_x)

    def get_amount_out(self, amount_in: float, is_x_to_y: bool):
        """Return output amount from a swap using fee-adjusted input."""
        amount_in_with_fee = amount_in * (1 - self.fee_rate)

        if is_x_to_y:
            amount_out = self.reserve_y * amount_in_with_fee / (self.reserve_x + amount_in_with_fee)
        else:
            amount_out = self.reserve_x * amount_in_with_fee / (self.reserve_y + amount_in_with_fee)
        return amount_out

    def swap(self, order: Order):
        """Execute one AMM swap and return it as a single-trade list.

        SELL: input is X, output is Y.
        BUY:  input is Y, output is X.
        """
        is_x_to_y = True if order.side == Side.SELL else False
        amount_in = order.quantity
        amount_out = self.get_amount_out(amount_in, is_x_to_y)

        if is_x_to_y:
            self.reserve_x = self.reserve_x + amount_in
            self.reserve_y = self.reserve_y - amount_out
            # Effective realized price for sold X.
            eff_price = amount_out / amount_in
            volume_x = amount_in
        else:
            self.reserve_x = self.reserve_x - amount_out
            self.reserve_y = self.reserve_y + amount_in
            # Effective realized price for bought X.
            eff_price = amount_in / amount_out
            volume_x = amount_out

        trade = Trade(
            target=MarketType.AMM,
            taker_agent_id=order.agent_id,  
            side=order.side,
            price=eff_price,
            amount_out=amount_out,
            quantity=amount_in,
            timestamp=order.timestamp,
        )
        trade_info = (eff_price, volume_x, order.side)
        self.tape.append(trade_info)

        return [trade]
