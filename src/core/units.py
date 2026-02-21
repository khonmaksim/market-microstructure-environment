import math
from src.core.structures import Side

_TICK_SIZE = None
_LOT_SIZE = None

def configure_units(tick_size: float, lot_size: float) -> None:
    global _TICK_SIZE, _LOT_SIZE
    if tick_size <= 0 or lot_size <= 0:
        raise ValueError("tick_size and lot_size must be > 0")
    _TICK_SIZE = tick_size
    _LOT_SIZE = lot_size

def _require():
    if _TICK_SIZE is None or _LOT_SIZE is None:
        raise RuntimeError("Call configure_units(...) first")
    return _TICK_SIZE, _LOT_SIZE

def price_to_ticks(price: float, side=None) -> int:
    tick_size, _ = _require()
    x = price / tick_size
    if side == Side.BUY:
        return math.floor(x)
    if side == Side.SELL:
        return math.ceil(x)
    return round(x)

def qty_to_lots(qty: float) -> int:
    _, lot_size = _require()
    return math.floor(qty / lot_size)

def ticks_to_price(ticks: int) -> float:
    tick_size, _ = _require()
    return ticks * tick_size

def lots_to_qty(lots: int) -> float:
    _, lot_size = _require()
    return lots * lot_size