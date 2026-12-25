"""The value model: estimates each move's win chance and takes the best."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ludo_env.engine import LudoGame

from . import fast


class ValuePolicy:
    """Weights of a small network that scores the position after a move."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.arrays = arrays
        self.weights = tuple(
            np.ascontiguousarray(arrays[name], dtype=np.float32)
            for name in ("v1_w", "v1_b", "v2_w", "v2_b", "v3_w", "v3_b")
        )

    def save(self, path: str | Path) -> None:
        np.savez(path, **self.arrays)

    def win_chances(self, game: LudoGame, legal: list[int]) -> np.ndarray:
        """Chance that the player to move wins, after each of `legal`."""
        tokens = np.array(game.tokens, dtype=np.int64)
        present = np.array([s in game.seats for s in range(4)])
        return fast.move_values(
            tokens, present, game.current, game.dice, game.sixes,
            np.array(legal, dtype=np.int64), len(legal), *self.weights,
        )

    def probabilities_for(self, game: LudoGame, legal: list[int]) -> np.ndarray:
        """How strongly each move is preferred, for showing advice."""
        v = self.win_chances(game, legal)
        p = np.exp((v - v.max()) / 0.02)
        return p / p.sum()


class ValueAgent:
    def __init__(self, policy: ValuePolicy, name: str = "AI"):
        self.policy, self.name = policy, name

    def choose(self, game: LudoGame) -> int:
        return game.legal[int(self.policy.win_chances(game, game.legal).argmax())]
