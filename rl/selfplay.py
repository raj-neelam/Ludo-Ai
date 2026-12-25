"""The env the learner trains in: opponents are itself and its older versions."""

from __future__ import annotations

import numpy as np

from ludo_env import AdvancedHeuristicAgent, HeuristicAgent, LudoEnv, RandomAgent

from .policy import NumpyPolicy, PolicyAgent

# Who sits in each opponent seat. Older versions stop the agent from forgetting
# how to beat past styles; the simple bots stop it from only knowing itself.
LATEST, OLDER, BOTS, RANDOM = 0.50, 0.30, 0.15, 0.05


class SelfPlayEnv(LudoEnv):
    def __init__(self, pool_size: int = 20, seed: int = 0, **kwargs):
        super().__init__(**kwargs)
        self.pool: list[PolicyAgent] = []
        self.pool_size = pool_size
        self.pick = np.random.default_rng(seed)
        self.bots, self.random = (HeuristicAgent(), AdvancedHeuristicAgent()), RandomAgent(seed)

    def add_opponent(self, path: str) -> None:
        """Add a saved version. The oldest versions are thinned out, not dropped."""
        self.pool.append(PolicyAgent(NumpyPolicy.load(path), "Self", True, int(self.pick.integers(2**31))))
        if len(self.pool) > self.pool_size:
            del self.pool[int(self.pick.integers(len(self.pool) // 2))]

    def _draw(self):
        x = self.pick.random()
        if not self.pool or x < RANDOM:
            return self.random if x < 0.5 else self._bot()
        if x < RANDOM + BOTS:
            return self._bot()
        if x < RANDOM + BOTS + OLDER:
            return self.pool[int(self.pick.integers(len(self.pool)))]
        return self.pool[-1]

    def _bot(self):
        return self.bots[int(self.pick.integers(len(self.bots)))]

    def reset(self, *, seed=None, options=None):
        self.set_opponents([self._draw() for _ in self.opponents])
        return super().reset(seed=seed, options=options)
