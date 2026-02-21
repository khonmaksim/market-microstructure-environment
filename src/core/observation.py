from src.core.states import LOBState, AgentState
from src.core.structures import Side
import math
import numpy as np
from collections import defaultdict

class ObservationBuilder:
    """Transforms raw market/agent state into fixed-size RL features."""

    def __init__(
        self,
        depth: int = 5,
        spread_ema_alpha: float = 0.02,
        vol_lambda: float = 0.94,
        rsi_period: int = 14,    
        max_inv_lots: int = 200,
        max_z: int = 5,
        max_spread_mult: int = 5,
        vol_ref_alpha: float = 0.2
    ):
        self.depth = depth
        self.spread_ema_alpha = spread_ema_alpha
        self.vol_lambda = vol_lambda
        self.rsi_period = rsi_period
        self.max_inv_lots = max_inv_lots
        self.max_z = max_z
        self.max_spread_mult = max_spread_mult
        self.vol_ref_alpha = vol_ref_alpha
        self.eps = 1e-12
        self.reset()

        self.clip_log = defaultdict(lambda: 0)
        self.next_feat_id = 0
        self.obs_count = 0

    def _best_bid_ask(self, bid_levels, ask_levels):
        bid_ticks = bid_levels[0][0] if bid_levels else None
        ask_ticks = ask_levels[0][0] if ask_levels else None
        return bid_ticks, ask_ticks

    def _mid_move_norm(self, mid):
        """Returns mid-price move normalized from ewma volatility"""
        if self.prev_mid is None:
            return 0
        r = math.log(mid / self.prev_mid)
        sigma = math.sqrt(self.ewma_var)
        return r /(sigma + self.eps) 

    def _vol_norm(self, vol):
        """Normalize current EWMA vol by slow EMA reference"""
        if self.vol_ref is None:
            self.vol_ref = vol
        else:
            a = self.vol_ref_alpha
            self.vol_ref = a * vol + (1-a) * self.vol_ref
        return vol / (self.vol_ref + self.eps)

    def _queue_imbalance(self, bid_levels, ask_levels, depth: int) -> float:
        bid_vol = sum(q for _, q in bid_levels[:depth])
        ask_vol = sum(q for _, q in ask_levels[:depth])
        return (bid_vol - ask_vol) / (bid_vol + ask_vol + self.eps)

    def _signed_vol(self, trades) -> float:
        signed = 0
        tot = 0
        for t in trades:
            s = 1 if t["side"] == Side.BUY else -1
            q = t["lots"]
            signed += s * q
            tot += q
        return signed / (tot + self.eps)
    
    def _update_spread_ema(self, spread: int) -> float:
        if self.spread_ema is None:
            self.spread_ema = spread
        else:
            a = self.spread_ema_alpha
            self.spread_ema = a * spread + (1 - a) * self.spread_ema
        return self.spread_ema
    
    def _update_ewma_vol(self, mid: float) -> float:
        if self.prev_mid is None:
            return math.sqrt(self.ewma_var)
        
        r = math.log(mid / self.prev_mid)
        self.ewma_var = self.vol_lambda * self.ewma_var + (1 - self.vol_lambda) * r * r
        return math.sqrt(self.ewma_var)

    def _update_rsi(self, mid: float) -> float:
        if self.prev_mid is None:
            return 50.0
        delta = mid - self.prev_mid
        gain = max(delta, 0)
        loss = max(-delta, 0)

        if self.avg_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)

            if len(self._seed_gains) < self.rsi_period:
                return 50.0

            self.avg_gain = sum(self._seed_gains) / self.rsi_period
            self.avg_loss = sum(self._seed_losses) / self.rsi_period
        else:
            n = self.rsi_period
            self.avg_gain = (self.avg_gain * (n - 1) + gain) / n
            self.avg_loss = (self.avg_loss * (n - 1) + loss) / n

        if self.avg_loss <= self.eps:
            return 100.0
        rs = self.avg_gain / self.avg_loss
        return 100 - 100 / (1 + rs)

    def _AQD_norm(self, b_ticks, a_ticks, mid_ticks):
        """Return Active Quoting Distances normalized by spread_ema"""
        dist_b = max(0, mid_ticks - b_ticks)
        dist_a = max(0, a_ticks - mid_ticks)
        scale = max(1, self.spread_ema, 0.5 * self.max_spread_mult)
        aqd_b = np.log1p(dist_b) / np.log1p(scale)
        aqd_a = np.log1p(dist_a) / np.log1p(scale)
        return aqd_b, aqd_a

    def _clip(self, x, lo, hi, clip_id=None):
        if clip_id:
            if x > hi or x < lo:
                self.clip_log[clip_id] += 1
        return max(lo, min(x, hi))
    
    def reset(self):
        self.prev_mid = None
        self.ewma_var = 0.0
        self.spread_ema = None
        self.vol_ref = None

        self.avg_gain = None
        self.avg_loss = None
        self._seed_gains = []
        self._seed_losses = []

    def update(self, lob_state: LOBState, agent_state: AgentState, terminal_t, time) -> dict[str,list]:
        self.obs_count += 1
        bid, ask = self._best_bid_ask(lob_state.bid_levels, lob_state.ask_levels)
        active_bids = agent_state.active_bids
        active_asks = agent_state.active_asks
        time_rem = (terminal_t - time) / terminal_t
        # Cold-start / empty-book fallback to keep observations finite.
        if bid is None or ask is None or not active_bids or not active_asks:
            return {
                "agent": [
                    self._clip(agent_state.inventory / self.max_inv_lots, -1, 1), 
                    0, 
                    0, 
                    self._clip(time_rem, 0, 1)
                ],
                "market": [0, 0, 0, 0, math.sqrt(self.ewma_var), 50.0],
            } 
        mid = (bid + ask) / 2
        spread = ask - bid
        self._update_spread_ema(spread)
        vol = self._update_ewma_vol(mid)
        mid_move_norm = self._mid_move_norm(mid)
        rsi = self._update_rsi(mid)
        imbalance = self._queue_imbalance(
            lob_state.bid_levels, lob_state.ask_levels, self.depth,
        )
        signed_volume = self._signed_vol(lob_state.trades)
        aqd_b_norm, aqd_a_norm = self._AQD_norm(
            active_bids[0].ticks, active_asks[0].ticks, mid
        )
        self.prev_mid = mid 

        return {
            "agent": [
                self._clip(agent_state.inventory / self.max_inv_lots, -1, 1, clip_id=0), 
                self._clip(aqd_b_norm, 0, self.max_z, clip_id=1), 
                self._clip(aqd_a_norm, 0, self.max_z, clip_id=2), 
                self._clip(time_rem, 0, 1, clip_id=3),
            ],
            "market": [
                self._clip(spread/self.spread_ema, 0, self.max_spread_mult, clip_id=4), 
                self._clip(mid_move_norm, -self.max_z, self.max_z, clip_id=5), 
                self._clip(imbalance, -1, 1, clip_id=6), 
                self._clip(signed_volume, -1, 1, clip_id=7), 
                self._clip(self._vol_norm(vol), 0, self.max_z, clip_id=8), 
                self._clip((rsi - 50)/50, -1, 1, clip_id=9), 
            ],
        } 
