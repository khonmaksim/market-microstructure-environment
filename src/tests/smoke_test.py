import argparse
import math
from statistics import mean
import numpy as np

from src.core.config import CONFIG
from src.core.structures import Side
from src.envs.market_engine import MarketEngine


def _pct(values, p):
    if not values:
        return float("nan")
    arr = np.asarray(values, dtype=float)
    return float(np.percentile(arr, p))


def _safe_mean(values):
    return float(mean(values)) if values else float("nan")


def _safe_std(values):
    if not values:
        return float("nan")
    return float(np.std(np.asarray(values, dtype=float)))


def run_episode(seed: int, max_steps: int, action: int):
    engine = MarketEngine(**CONFIG["engine"])
    obs, _ = engine.reset(seed=seed)

    role_ids = {
        "mm": engine.market_maker.agent_id,
        "taker": engine.market_taker.agent_id,
        "arb": engine.arbitrageur.agent_id,
        "insider": engine.insider.agent_id,
    }

    rewards = []
    req_counts = []
    trade_counts = []
    spreads = []
    mids = []
    true_vals = []
    bid_depths = []
    ask_depths = []
    liquidity_ok = []
    invalid_obs_steps = 0
    inv_by_role = {k: [] for k in role_ids}

    steps = 0
    terminated = False
    truncated = False

    for _ in range(max_steps):
        obs, reward, terminated, truncated, info = engine.step(action=action)
        steps += 1

        rewards.append(float(reward))
        req_counts.append(int(info.get("n_req_orders", 0)))
        trade_counts.append(int(info.get("n_trades", 0)))
        true_vals.append(float(engine.true_value / CONFIG["engine"]["tick_size"]))

        bids = engine.lob.get_levels(Side.BUY, depth=5, pad=False, in_ticks_lots=True)
        asks = engine.lob.get_levels(Side.SELL, depth=5, pad=False, in_ticks_lots=True)

        bid_depth = sum(q for _, q in bids)
        ask_depth = sum(q for _, q in asks)
        bid_depths.append(float(bid_depth))
        ask_depths.append(float(ask_depth))
        if bids and asks:
            spread_ticks = asks[0][0] - bids[0][0]
            spreads.append(float(spread_ticks))
            mids.append(float((bids[0][0] + asks[0][0]) / 2.0))
            liquidity_ok.append(1.0)
        else:
            liquidity_ok.append(0.0)

        for role, aid in role_ids.items():
            inv_lots = engine.clearing_house.get_agent_inv(aid, in_lots=True)
            inv_by_role[role].append(float(inv_lots))

        if any(np.any(~np.isfinite(v)) for v in obs.values()):
            invalid_obs_steps += 1

        if terminated or truncated:
            break

    total_req = sum(req_counts)
    total_trades = sum(trade_counts)
    exec_ratio = total_trades / max(1, total_req)

    clip_rates = {}
    ob = engine.obs_builder
    if hasattr(ob, "clip_log") and hasattr(ob, "obs_count"):
        denom = max(1, ob.obs_count)
        clip_rates = {int(k): float(v) / denom for k, v in ob.clip_log.items()}

    final_cash = {}
    final_inv_lots = {}
    for role, aid in role_ids.items():
        final_cash[role] = float(engine.clearing_house.get_agent_cash(aid))
        final_inv_lots[role] = float(engine.clearing_house.get_agent_inv(aid, in_lots=True))

    return {
        "seed": seed,
        "steps": steps,
        "terminated": terminated,
        "truncated": truncated,
        "reward_sum": float(sum(rewards)),
        "reward_mean": _safe_mean(rewards),
        "reward_std": _safe_std(rewards),
        "req_per_step": _safe_mean(req_counts),
        "trades_per_step": _safe_mean(trade_counts),
        "exec_ratio": exec_ratio,
        "liq_uptime": _safe_mean(liquidity_ok),
        "spread_mean": _safe_mean(spreads),
        "spread_p95": _pct(spreads, 95),
        "bid_depth_mean": _safe_mean(bid_depths),
        "ask_depth_mean": _safe_mean(ask_depths),
        "mid_std": _safe_std(mids),
        "true_value_std": _safe_std(true_vals),
        "invalid_obs_rate": invalid_obs_steps / max(1, steps),
        "clip_rates": clip_rates,
        "final_cash": final_cash,
        "final_inv_lots": final_inv_lots,
        "inv_abs_p95": {k: _pct([abs(x) for x in v], 95) for k, v in inv_by_role.items()},
    }


def print_episode_report(rep):
    print(f"\n=== EPISODE seed={rep['seed']} ===")
    print(f"steps={rep['steps']} terminated={rep['terminated']} truncated={rep['truncated']}")
    print(f"reward_sum={rep['reward_sum']:.4f} mean={rep['reward_mean']:.4f} std={rep['reward_std']:.4f}")
    print(f"req/step={rep['req_per_step']:.3f} trades/step={rep['trades_per_step']:.3f} exec_ratio={rep['exec_ratio']:.3f}")
    print(f"liq_uptime={rep['liq_uptime']:.3f} spread_mean={rep['spread_mean']:.3f} spread_p95={rep['spread_p95']:.3f}")
    print(f"bid_depth_mean={rep['bid_depth_mean']:.3f} ask_depth_mean={rep['ask_depth_mean']:.3f}")
    print(f"mid_std={rep['mid_std']:.4f} true_value_std={rep['true_value_std']:.4f}")
    print(f"invalid_obs_rate={rep['invalid_obs_rate']:.4f}")
    print(f"final_inv_lots={rep['final_inv_lots']}")
    print(f"final_cash={rep['final_cash']}")
    if rep["clip_rates"]:
        print(f"clip_rates={rep['clip_rates']}")


def print_aggregate(reports):
    if not reports:
        return
    keys = [
        "reward_sum", "reward_mean", "reward_std", "req_per_step", "trades_per_step",
        "exec_ratio", "liq_uptime", "spread_mean", "spread_p95", "bid_depth_mean",
        "ask_depth_mean", "mid_std", "true_value_std", "invalid_obs_rate",
    ]
    print("\n=== AGGREGATE ===")
    for k in keys:
        vals = [r[k] for r in reports if math.isfinite(r[k])]
        if vals:
            print(f"{k}: mean={np.mean(vals):.4f} std={np.std(vals):.4f}")

    # config tuning hints
    liq = np.mean([r["liq_uptime"] for r in reports])
    spr = np.mean([r["spread_mean"] for r in reports if math.isfinite(r["spread_mean"])])
    trd = np.mean([r["trades_per_step"] for r in reports])

    print("\n=== TUNING HINTS ===")
    if liq < 0.80:
        print("- Liquidity uptime is low: increase market_maker.base_qty or reduce market_taker.lambda_rate.")
    if math.isfinite(spr) and spr > 10:
        print("- Spread is wide: reduce market_maker.gamma or increase market_taker activity.")
    if trd < 0.3:
        print("- Trade rate is low: reduce insider/arbitrageur edge_threshold or raise taker intensity.")
    if any(r["invalid_obs_rate"] > 0 for r in reports):
        print("- Invalid observations detected: check feature normalization/clipping and empty-book handling.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--action", type=int, default=0, help="RL action passed to engine.step")
    parser.add_argument("--seed0", type=int, default=0)
    args = parser.parse_args()

    reports = []
    for i in range(args.episodes):
        rep = run_episode(seed=args.seed0 + i, max_steps=args.steps, action=args.action)
        reports.append(rep)
        print_episode_report(rep)

    print_aggregate(reports)


if __name__ == "__main__":
    main()
