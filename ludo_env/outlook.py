"""Chances for the next turn: who can capture whom, and what it would cost.

These are close estimates, not exact odds. They look at each opponent's next
roll, plus the second roll after a six, and ignore blocks on the way.
"""

from __future__ import annotations

from .constants import BASE, LAST_TRACK, SAFE_SQUARES, START, START_INDEX, TRACK_LEN
from .engine import LudoGame

_TRACK = [
    [-1] + [(start + p - 1) % TRACK_LEN for p in range(START, LAST_TRACK + 1)] + [-1] * 6
    for start in START_INDEX
]

# Chance of moving exactly `gap` squares in one turn: directly, or after a six.
_REACH = [0.0] + [1 / 6] * 5 + [1 / 6] + [1 / 36] * 6
_FROM_BASE = [0.0] + [1 / 36] * 6


def hit_chance(seat: int, square: int, tokens, seats) -> float:
    """Chance that an opponent of `seat` lands on this unsafe square next turn."""
    escape = 1.0
    for other in seats:
        if other == seat:
            continue
        ahead = (square - START_INDEX[other]) % TRACK_LEN + 1  # the square in their numbers
        if ahead > LAST_TRACK:
            continue
        chance, seen = 0.0, set()
        for p in tokens[other]:
            if p in seen or p >= ahead:
                continue
            seen.add(p)
            if p == BASE:
                if ahead - START <= 6:
                    chance += _FROM_BASE[ahead - START]
            elif ahead - p <= 12:
                chance += _REACH[ahead - p]
        escape *= 1.0 - min(chance, 1.0)
    return 1.0 - escape


def exposure(seat: int, tokens, seats, blocks: bool) -> list[float]:
    """Chance of losing each token of `seat` before its next turn."""
    row, track = tokens[seat], _TRACK[seat]
    out = []
    for p in row:
        square = track[p]
        if square < 0 or square in SAFE_SQUARES or (blocks and row.count(p) > 1):
            out.append(0.0)
        else:
            out.append(hit_chance(seat, square, tokens, seats))
    return out


def threat(seat: int, progress: int, tokens, seats, blocks: bool) -> float:
    """Squares the opponents are expected to lose to this token next turn."""
    if not START <= progress <= LAST_TRACK:
        return 0.0
    square, total = _TRACK[seat][progress], 0.0
    for other in seats:
        if other == seat:
            continue
        row, track = tokens[other], _TRACK[other]
        for p in row:
            target = track[p]
            if target < 0 or target in SAFE_SQUARES or (blocks and row.count(p) > 1):
                continue
            gap = (target - square) % TRACK_LEN
            if 1 <= gap <= 12 and progress + gap <= LAST_TRACK:
                total += _REACH[gap] * p
    return total


def after(game: LudoGame, token: int) -> tuple[list[list[int]], list[tuple[int, int, int]], int]:
    """The position if this token moved: all tokens, captures, new progress."""
    seat = game.current
    p = game.tokens[seat][token]
    end = START if p == BASE else p + game.dice
    victims = game.victims(seat, end)
    tokens = [list(row) for row in game.tokens]
    for other, i, _ in victims:
        tokens[other][i] = BASE
    tokens[seat][token] = end
    return tokens, victims, end
