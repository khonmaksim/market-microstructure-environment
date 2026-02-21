import numpy as np
import matplotlib.pyplot as plt

from src.core.config import CONFIG
from src.core.structures import Side
from src.envs.market_engine import MarketEngine


def run_and_collect(n_steps=3000, depth=10, seed=0, action=1):
    engine = MarketEngine(**CONFIG["engine"])
    engine.reset(seed=seed)

    t = []
    mid = []
    true_value = []
    best_bid = []
    best_ask = []

    bid_px_levels = [[] for _ in range(depth)]
    ask_px_levels = [[] for _ in range(depth)]
    bid_qty_levels = [[] for _ in range(depth)]
    ask_qty_levels = [[] for _ in range(depth)]

    for i in range(n_steps):
        _, _, terminated, truncated, _ = engine.step(action=action)

        bid_levels = engine.lob.get_levels(Side.BUY, depth=depth, pad=True, in_ticks_lots=False)
        ask_levels = engine.lob.get_levels(Side.SELL, depth=depth, pad=True, in_ticks_lots=False)

        t.append(i)
        mid.append(engine._mid_price(in_ticks=False))
        true_value.append(engine.true_value)

        b0p, b0q = bid_levels[0]
        a0p, a0q = ask_levels[0]
        best_bid.append(b0p if b0q > 0 else np.nan)
        best_ask.append(a0p if a0q > 0 else np.nan)

        for lvl in range(depth):
            bp, bq = bid_levels[lvl]
            ap, aq = ask_levels[lvl]

            bid_px_levels[lvl].append(bp if bq > 0 else np.nan)
            ask_px_levels[lvl].append(ap if aq > 0 else np.nan)
            bid_qty_levels[lvl].append(bq)
            ask_qty_levels[lvl].append(aq)

        if terminated or truncated:
            break

    return {
        "t": np.array(t),
        "mid": np.array(mid),
        "true_value": np.array(true_value),
        "best_bid": np.array(best_bid),
        "best_ask": np.array(best_ask),
        "bid_px_levels": [np.array(x) for x in bid_px_levels],
        "ask_px_levels": [np.array(x) for x in ask_px_levels],
        "bid_qty_levels": [np.array(x) for x in bid_qty_levels],
        "ask_qty_levels": [np.array(x) for x in ask_qty_levels],
    }


def plot_data(data, depth=5):
    t = data["t"]

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16, 9), sharex=True, gridspec_kw={"height_ratios": [2, 3]}
    )

    # Panel 1: mid + true value + best bid/ask
    ax1.plot(t, data["mid"], label="mid_price", color="black", linewidth=1.6)
    ax1.plot(t, data["true_value"], label="true_value", color="tab:green", linewidth=1.4, alpha=0.9)
    ax1.plot(t, data["best_bid"], label="best_bid", color="tab:blue", linewidth=1.0, alpha=0.85)
    ax1.plot(t, data["best_ask"], label="best_ask", color="tab:red", linewidth=1.0, alpha=0.85)
    ax1.set_ylabel("Price")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    # Panel 2: bid/ask levels over time (line + size by qty)
    for lvl in range(depth):
        alpha = max(0.15, 0.55 - 0.08 * lvl)

        bid_p = data["bid_px_levels"][lvl]
        ask_p = data["ask_px_levels"][lvl]
        bid_q = data["bid_qty_levels"][lvl]
        ask_q = data["ask_qty_levels"][lvl]

        ax2.plot(t, bid_p, color="tab:blue", alpha=alpha, linewidth=0.9)
        ax2.plot(t, ask_p, color="tab:red", alpha=alpha, linewidth=0.9)

        # marker size proportional to sqrt(qty) so large quantities don't dominate
        ax2.scatter(t, bid_p, s=2.0 * np.sqrt(np.maximum(bid_q, 0.0)), color="tab:blue", alpha=0.20)
        ax2.scatter(t, ask_p, s=2.0 * np.sqrt(np.maximum(ask_q, 0.0)), color="tab:red", alpha=0.20)

    ax2.set_xlabel("Step")
    ax2.set_ylabel("Level Prices")
    ax2.grid(alpha=0.25)
    ax2.set_title("Bid/Ask Levels (top depth)")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    depth = 5
    data = run_and_collect(n_steps=10000, depth=depth, seed=2, action=1)
    plot_data(data, depth=depth)
