# src/tests/smoke_test.py
import argparse
from collections import defaultdict
import numpy as np

from src.core.config import CONFIG
from src.core.structures import MarketType, OrderType, Side
from src.envs.market_engine import MarketEngine


def _order_qty(order, lot_size: float) -> float:
    if getattr(order, "quantity", None) is not None:
        return float(order.quantity)
    if getattr(order, "lots", None) is not None:
        return float(order.lots) * lot_size
    return 0.0


class BehaviorMonitor:
    def __init__(self, agent_ids: dict[str, int], tick_size: float, lot_size: float):
        self.agent_ids = agent_ids
        self.tick_size = tick_size
        self.lot_size = lot_size

        self.req = defaultdict(lambda: defaultdict(float))
        self.trd = defaultdict(lambda: defaultdict(float))
        self.inv_hist = defaultdict(list)
        self.pnl_hist = defaultdict(list)

        self.rewards = []
        self.req_per_step = []
        self.trd_per_step = []
        self.spreads = []
        self.mid_vals = []
        self.true_vals = []
        self.mid_true_abs_err = []
        self.liq_uptime = []

    def record_req_orders(self, req_orders, mid_price):
        for o in req_orders:
            aid = o.agent_id
            qty = _order_qty(o, self.lot_size)

            self.req[aid]["orders"] += 1
            self.req[aid]["req_qty"] += qty

            if o.order_type == OrderType.MARKET:
                self.req[aid]["market_orders"] += 1
            else:
                self.req[aid]["limit_orders"] += 1
                if o.target == MarketType.LOB and mid_price is not None:
                    if getattr(o, "price", None) is not None:
                        dist_ticks = abs((float(o.price) - float(mid_price)) / self.tick_size)
                    elif getattr(o, "ticks", None) is not None:
                        mid_ticks = float(mid_price) / self.tick_size
                        dist_ticks = abs(float(o.ticks) - mid_ticks)
                    else:
                        dist_ticks = None
                    if dist_ticks is not None and np.isfinite(dist_ticks):
                        self.req[aid]["quote_dist_ticks_sum"] += dist_ticks
                        self.req[aid]["quote_dist_ticks_n"] += 1

            if o.side == Side.BUY:
                self.req[aid]["buy_orders"] += 1
            elif o.side == Side.SELL:
                self.req[aid]["sell_orders"] += 1

            if o.target == MarketType.LOB:
                self.req[aid]["lob_orders"] += 1
            elif o.target == MarketType.AMM:
                self.req[aid]["amm_orders"] += 1

    def record_trades(self, trades):
        for t in trades:
            qty = float(getattr(t, "quantity", 0.0) or 0.0)

            if t.target == MarketType.LOB:
                taker = getattr(t, "taker_agent_id", None)
                maker = getattr(t, "maker_agent_id", None)

                if taker is not None:
                    self.trd[taker]["trades"] += 1
                    self.trd[taker]["taker_qty"] += qty
                    self.trd[taker]["traded_qty"] += qty
                if maker is not None:
                    self.trd[maker]["trades"] += 1
                    self.trd[maker]["maker_qty"] += qty
                    self.trd[maker]["traded_qty"] += qty
            else:
                taker = getattr(t, "taker_agent_id", None)
                if taker is not None:
                    self.trd[taker]["trades"] += 1
                    self.trd[taker]["amm_qty"] += qty
                    self.trd[taker]["traded_qty"] += qty

    def record_step(self, engine, reward, info):
        self.rewards.append(float(reward))
        self.req_per_step.append(float(info.get("n_req_orders", 0)))
        self.trd_per_step.append(float(info.get("n_trades", 0)))

        bids = engine.lob.get_levels(Side.BUY, depth=1, pad=False, in_ticks_lots=True)
        asks = engine.lob.get_levels(Side.SELL, depth=1, pad=False, in_ticks_lots=True)

        if bids and asks:
            spread = asks[0][0] - bids[0][0]
            self.spreads.append(float(spread))
            self.liq_uptime.append(1.0)
        else:
            self.liq_uptime.append(0.0)

        mid = float(engine._mid_price(in_ticks=False))
        tv = float(engine.true_value)
        self.mid_vals.append(mid)
        self.true_vals.append(tv)
        self.mid_true_abs_err.append(abs(mid - tv))

        for _, aid in self.agent_ids.items():
            inv = float(engine.clearing_house.get_agent_inv(aid, in_lots=False))
            pnl = float(engine.clearing_house.eval_position(aid, mid))
            self.inv_hist[aid].append(inv)
            self.pnl_hist[aid].append(pnl)

    def _safe_mean(self, xs):
        return float(np.mean(xs)) if xs else float("nan")

    def _safe_std(self, xs):
        return float(np.std(xs)) if xs else float("nan")

    def _safe_p95(self, xs):
        return float(np.percentile(xs, 95)) if xs else float("nan")

    def summarize(self, engine):
        print("\n=== GLOBAL ===")
        print(f"reward_mean={self._safe_mean(self.rewards):.4f} reward_std={self._safe_std(self.rewards):.4f}")
        print(f"req_per_step={self._safe_mean(self.req_per_step):.3f} trades_per_step={self._safe_mean(self.trd_per_step):.3f}")
        print(f"exec_ratio={sum(self.trd_per_step)/max(1.0, sum(self.req_per_step)):.3f}")
        print(f"liq_uptime={self._safe_mean(self.liq_uptime):.3f}")
        print(f"spread_mean_ticks={self._safe_mean(self.spreads):.3f} spread_p95_ticks={self._safe_p95(self.spreads):.3f}")
        print(f"mid_true_mae={self._safe_mean(self.mid_true_abs_err):.4f}")
        print(f"mid_std={self._safe_std(self.mid_vals):.4f} true_std={self._safe_std(self.true_vals):.4f}")

        print("\n=== AGENT BEHAVIOR ===")
        for role, aid in self.agent_ids.items():
            rq = self.req[aid]
            td = self.trd[aid]
            inv = np.asarray(self.inv_hist[aid], dtype=float)
            pnl = np.asarray(self.pnl_hist[aid], dtype=float)

            orders = rq.get("orders", 0.0)
            market_share = rq.get("market_orders", 0.0) / max(1.0, orders)
            buy_share = rq.get("buy_orders", 0.0) / max(1.0, orders)
            lob_share = rq.get("lob_orders", 0.0) / max(1.0, orders)
            fill_ratio = td.get("traded_qty", 0.0) / max(1e-12, rq.get("req_qty", 0.0))
            quote_dist = rq.get("quote_dist_ticks_sum", 0.0) / max(1.0, rq.get("quote_dist_ticks_n", 0.0))
            taker_share = td.get("taker_qty", 0.0) / max(1e-12, td.get("traded_qty", 0.0))

            print(
                f"{role:8s} "
                f"orders={orders:.0f} market_share={market_share:.2f} buy_share={buy_share:.2f} "
                f"lob_share={lob_share:.2f} fill_ratio={fill_ratio:.2f} taker_share={taker_share:.2f} "
                f"quote_dist_ticks={quote_dist:.2f} "
                f"inv_abs_p95={np.percentile(np.abs(inv),95) if inv.size else np.nan:.3f} "
                f"pnl_final={pnl[-1] if pnl.size else np.nan:.3f}"
            )

        if hasattr(engine.obs_builder, "clip_log") and hasattr(engine.obs_builder, "obs_count"):
            print("\n=== CLIP RATES ===")
            denom = max(1, engine.obs_builder.obs_count)
            for feat_id, c in sorted(engine.obs_builder.clip_log.items()):
                print(f"feature_{feat_id}: {c/denom:.3f}")


def run_smoke(episodes: int, steps: int, action: int, seed0: int):
    for ep in range(episodes):
        seed = seed0 + ep
        engine = MarketEngine(**CONFIG["engine"])
        engine.reset(seed=seed)

        agent_ids = {
            "mm": engine.market_maker.agent_id,
            "taker": engine.market_taker.agent_id,
            "arb": engine.arbitrageur.agent_id,
            "insider": engine.insider.agent_id,
        }
        monitor = BehaviorMonitor(agent_ids, CONFIG["engine"]["tick_size"], CONFIG["engine"]["lot_size"])

        step_ctx = {"mid_before": None}
        original_execute = engine._execute_req_orders

        def wrapped_execute(req_orders):
            monitor.record_req_orders(req_orders, step_ctx["mid_before"])
            trades = original_execute(req_orders)
            monitor.record_trades(trades)
            return trades

        engine._execute_req_orders = wrapped_execute

        terminated = False
        truncated = False
        for _ in range(steps):
            step_ctx["mid_before"] = engine._mid_price(in_ticks=False)
            _, reward, terminated, truncated, info = engine.step(action=action)
            monitor.record_step(engine, reward, info)
            if terminated or truncated:
                break

        print(f"\n################ EPISODE {ep} seed={seed} terminated={terminated} truncated={truncated} ################")
        monitor.summarize(engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--action", type=int, default=1, help="RL action passed to engine.step")
    parser.add_argument("--seed0", type=int, default=0)
    args = parser.parse_args()

    run_smoke(episodes=args.episodes, steps=args.steps, action=args.action, seed0=args.seed0)
