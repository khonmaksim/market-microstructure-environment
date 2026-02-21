from src.core.structures import MarketType, Side
from src.core.units import qty_to_lots, lots_to_qty, ticks_to_price

class ClearingHouse:
    """Simple balance ledger for all registered agents."""

    def __init__(self):
        self.balances = {}

    def handle(self, trades: list):
        for trade in trades:
            if trade.target == MarketType.LOB:
                trade.price = ticks_to_price(trade.ticks)
                trade.quantity = lots_to_qty(trade.lots)
                maker = trade.maker_agent_id
                taker = trade.taker_agent_id
                if taker not in self.balances or maker not in self.balances:
                    raise RuntimeError("agent is not registered. add agent with TradeHandler.add_agent(agent_id)")
                # `trade.side` is taker side: BUY => taker gains X, SELL => taker loses X.
                trade_qty = trade.quantity if trade.side == Side.BUY else -trade.quantity
                price = trade.price
                notional = abs(trade_qty) * price
                maker_fee = float(trade.maker_fee or 0.0)
                taker_fee = float(trade.taker_fee or 0.0)

                taker_cash_delta = (-trade_qty * price) - (notional * taker_fee)
                maker_cash_delta = (trade_qty * price) - (notional * maker_fee)

                self.balances[taker]['X'] += trade_qty
                self.balances[taker]['Y'] += taker_cash_delta
                self.balances[maker]['X'] -= trade_qty
                self.balances[maker]['Y'] += maker_cash_delta
            else:
                agent_id = trade.taker_agent_id
                if agent_id not in self.balances:
                    raise RuntimeError("agent is not registered. add agent with TradeHandler.add_agent(agent_id)")
                if trade.side == Side.BUY:
                    asset_bought = 'X'
                    asset_sold = 'Y'
                else:
                    asset_bought = 'Y'
                    asset_sold = 'X'
                # AMM trade already carries amount_out and input quantity.
                self.balances[agent_id][asset_bought] += trade.amount_out
                self.balances[agent_id][asset_sold] -= trade.quantity

    def add_agent(self, agent_id, x_balance: float = 0, y_balance: float = 0) -> None:
        """Add new agent or overwrite an existing one"""
        self.balances[agent_id] = {'X': x_balance, 'Y': y_balance}

    def eval_position(self, agent_id: int, mid_price: float) -> float:
        cash = self.get_agent_cash(agent_id)
        inv = self.get_agent_inv(agent_id, in_lots=False)
        return cash + inv * mid_price

    def get_agent_inv(self, agent_id: int, in_lots=False) -> float:
        inv = self.balances[agent_id]['X']
        return qty_to_lots(inv) if in_lots else inv

    def get_agent_cash(self, agent_id: int) -> float:
        return self.balances[agent_id]['Y']
