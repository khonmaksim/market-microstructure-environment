from dataclasses import dataclass, field
from enum import Enum

class Side(Enum):
    BUY = 0
    SELL = 1

class MarketType(Enum):
    LOB = 0
    AMM = 1

class OrderType(Enum):
    MARKET = 0
    LIMIT = 1

@dataclass
class Trade:
    target: MarketType
    taker_agent_id: int
    timestamp: float
    side: Side 
    price: float | None = None
    quantity: float | None = None
    ticks: int | None = None
    lots: int | None = None
    maker_agent_id: int | None = None
    amount_out: float | None = None
    maker_fee: float | None = None
    taker_fee: float | None = None


@dataclass
class RequestOrder:
    agent_id: int
    side: Side
    target: MarketType = MarketType.LOB
    order_type: OrderType = OrderType.MARKET
    price: float | None = None
    quantity: float | None = None
    ticks: int | None = None
    lots: int | None = None

@dataclass(order=True)
class Order:
    agent_id: int = field(compare=False)
    order_id: int
    timestamp: float
    side: Side = field(compare=False)
    target: MarketType = MarketType.LOB
    order_type: OrderType = field(default=OrderType.MARKET, compare=False)
    price: float | None = None
    quantity: float | None = None
    ticks: int | None = None
    lots: int | None = None