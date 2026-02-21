from src.core.units import price_to_ticks, ticks_to_price, qty_to_lots, lots_to_qty 
from src.core.structures import Order, RequestOrder, MarketType, OrderType

class OrderAssembler:
    """Validate RequestOrder payloads and normalize them into executable Orders."""

    def assemble(
        self,
        req_order: RequestOrder,
        order_id: int, 
        timestamp: int,
    ) -> Order:
        if req_order.target == MarketType.LOB:
            ticks = req_order.ticks
            lots = req_order.lots
            price = req_order.price
            qty = req_order.quantity

            # Reject malformed or non-positive order inputs early.
            if ticks is not None and ticks <= 0:
                raise ValueError("ticks must be > 0")
            if lots is not None and lots <= 0:
                raise ValueError("lots must be > 0")
            if price is not None and price <= 0:
                raise ValueError("price must be > 0")
            if qty is not None and qty <= 0:
                raise ValueError("quantity must be > 0")
            if req_order.order_type == OrderType.LIMIT and ticks is None and price is None:
                raise ValueError("LIMIT order requires price or ticks")
            if lots is None and qty is None:
                raise ValueError("order requires quantity or lots")

            # Use lots/ticks as canonical internal units.
            if lots is None:
                lots = qty_to_lots(qty)
            qty = lots_to_qty(lots)
            if req_order.order_type == OrderType.LIMIT:
                if ticks is None:
                    ticks = price_to_ticks(price, req_order.side)
                price = ticks_to_price(ticks)


            return Order(
                agent_id=req_order.agent_id,
                order_id=order_id,
                timestamp=timestamp,
                side=req_order.side,
                target=req_order.target,
                order_type=req_order.order_type,
                price=price,
                quantity=qty,
                ticks=ticks,
                lots=lots,
            )
        else:
            # AMM orders are quantity-based; no tick/lot conversion needed.
            return Order(
                agent_id=req_order.agent_id,
                order_id=order_id,
                timestamp=timestamp,
                side=req_order.side,
                target=req_order.target,
                quantity=req_order.quantity,
            )
