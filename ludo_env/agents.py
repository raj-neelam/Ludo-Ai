"""Players that can fill a seat. A trained model plugs in through ModelAgent."""

from __future__ import annotations

import random
from typing import Protocol

import numpy as np

from .constants import BASE, HOME, LAST_TRACK, NUM_TOKENS, SAFE_SQUARES, START, track_index
from .engine import LudoGame
from .observation import danger, encode, enemy_tokens
from .outlook import after, exposure, threat


class Agent(Protocol):
    name: str

    def choose(self, game: LudoGame) -> int:
        """Pick one of game.legal for game.current."""


class RandomAgent:
    name = "Random"

    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def choose(self, game: LudoGame) -> int:
        return self.rng.choice(game.legal)


class HeuristicAgent:
    """Sensible hand-written play: capture, get home, stay safe, run from danger."""

    name = "Heuristic"

    def choose(self, game: LudoGame) -> int:
        seat = game.current
        enemies = enemy_tokens(game, seat)
        return max(game.legal, key=lambda t: self._score(game, seat, t, enemies))

    @staticmethod
    def _score(game: LudoGame, seat: int, token: int, enemies) -> float:
        p = game.tokens[seat][token]
        end = START if p == BASE else p + game.dice
        target = track_index(seat, end)
        victims = game.victims(seat, end)
        score = end / HOME
        score += sum(4 + 6 * v[2] / HOME for v in victims)
        if end == HOME:
            score += 4
        if p == BASE:
            score += 3
        if target in SAFE_SQUARES or p <= LAST_TRACK < end:
            score += 2
        score += danger(track_index(seat, p), enemies) * (1 + 3 * p / HOME)
        score -= danger(target, enemies, target if victims else -1) * (1 + 3 * end / HOME)
        return score


class AdvancedHeuristicAgent:
    """Counts squares: what a move gains, minus what it is likely to lose."""

    name = "Advanced heuristic"

    def __init__(self, risk=1.0, hunt=0.5, extra=8.0, leave=8.0, safe=2.0, home=4.0):
        self.risk, self.hunt, self.extra = risk, hunt, extra
        self.leave, self.safe, self.home = leave, safe, home

    def choose(self, game: LudoGame) -> int:
        return max(game.legal, key=lambda t: self._score(game, t))

    def _score(self, game: LudoGame, token: int) -> float:
        seat, blocks = game.current, game.rules.blocks
        start = game.tokens[seat][token]
        tokens, victims, end = after(game, token)
        row = tokens[seat]
        score = end - start + sum(v[2] for v in victims)
        if victims or end == HOME:
            score += self.extra
        if start == BASE:
            score += self.leave
        if end == HOME:
            score += self.home
        score += self.safe * sum(track_index(seat, p) in SAFE_SQUARES or p > LAST_TRACK for p in row)
        lost = exposure(seat, tokens, game.seats, blocks)
        score -= self.risk * sum(chance * p for chance, p in zip(lost, row))
        score += self.hunt * sum(threat(seat, p, tokens, game.seats, blocks) for p in row)
        return score


class ModelAgent:
    """Wraps any model with predict(obs, action_masks=...), such as MaskablePPO."""

    def __init__(self, model, name: str = "PPO", deterministic: bool = True):
        self.model, self.name, self.deterministic = model, name, deterministic

    def choose(self, game: LudoGame) -> int:
        mask = np.zeros(NUM_TOKENS, dtype=bool)
        mask[game.legal] = True
        action, _ = self.model.predict(
            encode(game, game.current), action_masks=mask, deterministic=self.deterministic
        )
        return int(action)
