from __future__ import annotations

from gymnasium import Env, spaces
import numpy as np

from src.envs.market_engine import MarketEngine
from src.core.config import CONFIG

class MarketMakingEnv(Env):
    def __init__(
        self,
        engine: MarketEngine,
        init_x: float = 0.0,
        init_y: float = 0.0,
    ):
        self.engine = engine
        self.init_x_balance = init_x
        self.init_y_balance = init_y
        cfg = CONFIG["observation"]
        self.observation_space = spaces.Dict({
            "agent": spaces.Box(
                low=np.array([-1, 0, 0, 0], dtype=np.float32),
                high=np.array([1, cfg["max_z"], cfg["max_z"], 1], dtype=np.float32),
            ),
            "market": spaces.Box(
                low=np.array([0, -cfg["max_z"], -1, -1, 0, -1], dtype=np.float32),
                high=np.array([cfg["max_spread_mult"], cfg["max_z"], 1, 1, cfg["max_z"], 1], dtype=np.float32),
            ),
        })
        self.action_space = spaces.Discrete(10)

    def reset(self, *, seed: int | None = None, options=None):
        return self.engine.reset(seed=seed, is_rl=True)

    def step(self, action: int):
        return self.engine.step(action)
