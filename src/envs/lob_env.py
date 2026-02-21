from src.core.structures import *
from src.core.units import ticks_to_price, lots_to_qty
from src.core.states import LOBState
import heapq
from collections import deque, defaultdict
from itertools import groupby

class LOB:
    """Limit order book matching engine operating in ticks/lots.

    - Bids/asks are stored in heaps for O(log n) insertion/pop.
    - Order priority is price-time based via (ticks, timestamp, order_id).
    - Cancellations are lazy: ids are marked and cleaned from heap tops on demand.
    """

    def __init__(self, maker_fee=0.0002, taker_fee=0.0005):
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        # Heap tuple schema: (ticks_or_neg_ticks, timestamp, order_id)
        self.bids = []  # Buyers (max-heap via negated ticks)
        self.asks = []  # Sellers (min-heap)
        self.order_by_id = {}
        self.active_by_agent = defaultdict(lambda: {Side.BUY: set(), Side.SELL: set()})
        self.cancelled_order_ids = set()
        self.tape = deque(maxlen=20)

    def _book(self, side: Side):
        # Always clean stale/cancelled heap heads before reading the book.
        self._cleanup(side)
        return self.bids if side == Side.BUY else self.asks

    def _top_ticks(self, side: Side):
        book = self._book(side)
        if book:
            return -book[0][0] if side == Side.BUY else book[0][0]

    def _cleanup(self, side: Side):
        book = self.bids if side == Side.BUY else self.asks

        # Drop invalid heap heads eagerly so best-level reads stay valid.
        while book and (book[0][2] in self.cancelled_order_ids or book[0][2] not in self.order_by_id):
            self.cancelled_order_ids.discard(book[0][2])
            heapq.heappop(book)

        # Rebuild heaps when cancellation tombstones become too dense.
        if len(self.cancelled_order_ids) > 0.15 * (len(self.bids) + len(self.asks)):
            live = []
            new_books = []
            for book in [self.bids, self.asks]:
                live = [
                    o for o in book
                    if o[2] in self.order_by_id and o[2] not in self.cancelled_order_ids
                ]
                heapq.heapify(live)
                new_books.append(live)

            self.bids, self.asks = new_books
            self.cancelled_order_ids = set()

    def _sort_index(self, order: Order) -> tuple[int, float, int]:
        """Return heap key preserving price-time priority."""
        if order.side == Side.BUY:
            return (-order.ticks, order.timestamp, order.order_id)
        else:
            return (order.ticks, order.timestamp, order.order_id)

    def _process_match(self, order):
        """Match incoming order against opposite book side until filled or blocked."""
        trades = []
        side = order.side
        if side == Side.BUY:
            opposite_side = Side.SELL
            opposite_book = self.asks
            def price_match(order, maker_ticks):
                return True if order.order_type == OrderType.MARKET else (order.ticks >= maker_ticks)
        else:
            opposite_side = Side.BUY
            opposite_book = self.bids
            def price_match(order, maker_ticks):
                return True if order.order_type == OrderType.MARKET else (order.ticks <= maker_ticks)

        while order.lots > 0:
            # Keep opposite heap head consistent with order registry.
            self._cleanup(opposite_side)
            while opposite_book and opposite_book[0][2] not in self.order_by_id:
                heapq.heappop(opposite_book)
            if not opposite_book:
                break
            maker_oid = opposite_book[0][2]
            maker_order = self.order_by_id[maker_oid]
            
            if not price_match(order, maker_order.ticks):
                break

            heapq.heappop(opposite_book)            
            trade_lots = min(order.lots, maker_order.lots)
            maker_order.lots -= trade_lots
            order.lots -= trade_lots

            trade = Trade(
                target=MarketType.LOB,
                maker_agent_id=maker_order.agent_id, 
                taker_agent_id=order.agent_id,
                side=side,
                ticks=maker_order.ticks,
                lots=trade_lots,
                timestamp=order.timestamp,
                maker_fee=self.maker_fee,
                taker_fee=self.taker_fee,
            )
            trades.append(trade)

            # Keep compact recent trade history for observation features.
            self.tape.append({'ticks': maker_order.ticks, 'lots': trade_lots, 'side': side})

            # Re-queue partially filled maker orders at same priority level.
            if maker_order.lots > 0:
                heapq.heappush(opposite_book, self._sort_index(maker_order))
            else:
                self.order_by_id.pop(maker_oid, None)
                self.active_by_agent[maker_order.agent_id][maker_order.side].discard(maker_oid)
        return trades

    def add_order(self, order: Order) -> list[Trade]:
        """Insert order; match immediately; rest limit remainder if unfilled."""
        trades = self._process_match(order)
        if order.order_type == OrderType.LIMIT and order.lots > 0:
            self.order_by_id[order.order_id] = order
            self.active_by_agent[order.agent_id][order.side].add(order.order_id)
            heapq.heappush(self._book(order.side), self._sort_index(order))

        return trades

    def cancel(self, order_id: int) -> bool:
        """Cancel by id; actual heap removal occurs lazily in `_cleanup`."""
        if order_id is not None and order_id >= 0:
            o = self.order_by_id.pop(order_id, None)
            if o is None:
                return False
            self.active_by_agent[o.agent_id][o.side].discard(order_id)
            self.cancelled_order_ids.add(order_id)
            return True

    def get_levels(
        self, 
        side: Side, 
        depth=5, 
        pad: bool = False, 
        in_ticks_lots: bool = False
    ) -> list[tuple[float,float]]:
        """Aggregate resting orders into price levels up to `depth`."""
        self._cleanup(side)
        book = self._book(side)
        is_buy_side = side == Side.BUY

        live_orders = [
            o for o in book if o[2] in self.order_by_id and o[2] not in self.cancelled_order_ids
        ]
        levels = []
        sorted_orders = sorted(live_orders, key=lambda x: abs(x[0]), reverse=is_buy_side)

        for ticks, group in groupby(sorted_orders, key=lambda x: abs(x[0])):
            lots = sum([self.order_by_id[t[2]].lots for t in group])
            if in_ticks_lots:
                levels.append((ticks, lots))
            else:
                levels.append((ticks_to_price(ticks), lots_to_qty(lots)))
            if len(levels) == depth:
                break

        if pad:
            while len(levels) < depth:
                levels.append((0,0))

        return levels

    def get_spread(self, in_ticks=True):
        if self._book(Side.BUY) and self._book(Side.SELL):
            spread_ticks = self._top_ticks(Side.SELL) - self._top_ticks(Side.BUY)
        else:
            return None
        return spread_ticks if in_ticks else ticks_to_price(spread_ticks)     

    def get_mid(self, in_ticks=True):
        if self._book(Side.BUY) and self._book(Side.SELL):
            mid_ticks = 0.5 * (self._top_ticks(Side.BUY) + self._top_ticks(Side.SELL))
        elif self.bids:
            mid_ticks = self._top_ticks(Side.BUY)
        elif self.asks:
            mid_ticks = self._top_ticks(Side.SELL)
        elif self.tape:
            last_trade = self.tape[-1]
            mid_ticks = last_trade['ticks'] 
        else: 
            return None
        return mid_ticks if in_ticks else ticks_to_price(mid_ticks)

    def get_state(self, depth: int = 5, in_ticks=True) -> LOBState:
        return LOBState(
            bid_levels=self.get_levels(Side.BUY, depth, False, in_ticks),
            ask_levels=self.get_levels(Side.SELL, depth, False, in_ticks),
            trades=self.tape,
        )

    def get_active(self, agent_id: int) -> dict[str, list[Order]]:
        """Return live active orders by side for a specific agent."""
        if agent_id not in self.active_by_agent:
            return {
                'bids': [],
                'asks': [],
            }
        b_ids = self.active_by_agent[agent_id][Side.BUY]
        a_ids = self.active_by_agent[agent_id][Side.SELL]
        return {
            'bids': sorted([self.order_by_id[i] for i in b_ids if i in self.order_by_id], key=lambda x: x.ticks, reverse=True),
            'asks': sorted([self.order_by_id[i] for i in a_ids if i in self.order_by_id], key=lambda x: x.ticks, reverse=False),   
        }
