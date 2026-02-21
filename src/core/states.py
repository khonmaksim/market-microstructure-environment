from dataclasses import dataclass

@dataclass(frozen=True)
class LOBState:
    bid_levels: list[tuple]
    ask_levels: list[tuple]
    trades: tuple[dict]

@dataclass(frozen=True)
class AgentState:
    inventory: int
    active_bids: list
    active_asks: list
