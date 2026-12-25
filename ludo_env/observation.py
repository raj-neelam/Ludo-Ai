"""Turns a game into the numbers the agent sees, see docs.

The circular track is handled in three ways:

* The agent's own path is a straight line from 0 to 57. Each seat counts from
  its own start square, so the wrap-around never appears in its own progress.
* Opponents are described by *relative* distance around the circle (mod 52),
  which is the same whether or not the gap crosses square 0.
* Track positions are also given as (sin, cos), so square 51 and square 0 are
  neighbours for the network too.
"""

from __future__ import annotations

import math

import numpy as np

from .constants import (
    BASE,
    HOME,
    LAST_TRACK,
    NUM_TOKENS,
    SAFE_SQUARES,
    START,
    TRACK_LEN,
    is_safe,
    track_index,
)
from .engine import LudoGame
from .outlook import after, exposure, threat

OWN_FEATURES = (
    "progress", "in_base", "in_home_column", "is_home", "sin", "cos",
    "is_safe", "in_block", "dist_next_safe", "dist_home",
    "dist_enemy_ahead", "dist_enemy_behind", "danger_now",
    # What happens if this token is moved with the current dice:
    "can_move", "move_captures", "move_capture_value", "move_to_safe",
    "move_reaches_home", "move_makes_block", "danger_after",
)
ENEMY_FEATURES = ("present", "progress", "in_base", "is_home", "is_safe", "sin", "cos")
GLOBAL_FEATURES = tuple(f"dice_{i}" for i in range(1, 7)) + ("sixes_in_row",)

# Added for the second model. They sit after everything else, so a model trained
# on the first BASIC_SIZE numbers still works: it reads only those.
OUTLOOK_FEATURES = (
    "risk", "expected_loss", "threat",
    # If this token is moved with the current dice:
    "after_progress", "after_risk", "after_expected_loss", "after_threat",
    "after_team_loss", "after_extra_roll",
)

BASIC_SIZE = (
    NUM_TOKENS * len(OWN_FEATURES)
    + 3 * NUM_TOKENS * len(ENEMY_FEATURES)
    + len(GLOBAL_FEATURES)
)
OBS_SIZE = BASIC_SIZE + NUM_TOKENS * len(OUTLOOK_FEATURES) + 1  # and the team's expected loss

_CIRCLE = [
    (math.sin(2 * math.pi * i / TRACK_LEN), math.cos(2 * math.pi * i / TRACK_LEN))
    for i in range(TRACK_LEN)
]
# Squares to the next safe spot from each progress value. The home column is safe.
_NEXT_SAFE = [
    next(d for d in range(1, HOME + 1) if p + d > LAST_TRACK or (p + d - 1) % 13 in (0, 8))
    if START <= p <= LAST_TRACK else 0
    for p in range(HOME + 1)
]
_FAR = 26  # distances are clipped here: half a lap


def enemy_tokens(game: LudoGame, seat: int) -> list[tuple[int, int]]:
    """(track square, progress) of every opponent token on the track."""
    return [
        (track_index(other, p), p)
        for other in game.seats
        if other != seat
        for p in game.tokens[other]
        if START <= p <= LAST_TRACK
    ]


def danger(square: int, enemies: list[tuple[int, int]], gone: int = -1) -> int:
    """How many opponent tokens could capture on `square` with one roll.

    Tokens on `gone` are ignored: they are captured by the move being judged.
    """
    if square < 0 or square in SAFE_SQUARES:
        return 0
    count = 0
    for enemy_square, progress in enemies:
        gap = (square - enemy_square) % TRACK_LEN
        if 1 <= gap <= 6 and progress + gap <= LAST_TRACK and enemy_square != gone:
            count += 1
    return count


def encode(game: LudoGame, seat: int) -> np.ndarray:
    """Observation for `seat`, always from that seat's point of view."""
    mine = game.tokens[seat]
    enemies = enemy_tokens(game, seat)
    legal = game.legal if game.current == seat else ()
    origin = track_index(seat, START)
    out: list[float] = []

    for token, p in enumerate(mine):
        square = track_index(seat, p)
        on_track = square >= 0
        safe = is_safe(seat, p)
        in_block = on_track and not safe and mine.count(p) >= 2
        ahead = behind = _FAR
        if on_track:
            for enemy_square, _ in enemies:
                gap = (enemy_square - square) % TRACK_LEN
                ahead = min(ahead, gap)
                behind = min(behind, (TRACK_LEN - gap) % TRACK_LEN)
        blocked = in_block and game.rules.blocks
        sin, cos = _CIRCLE[p - 1] if on_track else (0.0, 0.0)
        out += (
            p / HOME, p == BASE, LAST_TRACK < p < HOME, p == HOME, sin, cos,
            safe, in_block, _NEXT_SAFE[p] / 13, (HOME - p) / HOME,
            ahead / _FAR, behind / _FAR,
            0.0 if blocked else min(danger(square, enemies), 4) / 4,
        )
        if token in legal:
            end = START if p == BASE else p + game.dice
            target = track_index(seat, end)
            victims = game.victims(seat, end)
            makes_block = target >= 0 and target not in SAFE_SQUARES and end in mine
            shielded = makes_block and game.rules.blocks
            out += (
                1.0, bool(victims), sum(v[2] for v in victims) / HOME,
                target in SAFE_SQUARES or end > LAST_TRACK, end == HOME, makes_block,
                0.0 if shielded
                else min(danger(target, enemies, target if victims else -1), 4) / 4,
            )
        else:
            out += (0.0,) * 7

    # Opponents in turn order, so "the player after me" is always in one slot.
    for offset in (1, 2, 3):
        other = (seat + offset) % 4
        if other not in game.seats:
            out += (0.0,) * (NUM_TOKENS * len(ENEMY_FEATURES))
            continue
        for p in sorted(game.tokens[other], reverse=True):
            square = track_index(other, p)
            sin, cos = _CIRCLE[(square - origin) % TRACK_LEN] if square >= 0 else (0.0, 0.0)
            out += (1.0, p / HOME, p == BASE, p == HOME, is_safe(other, p), sin, cos)

    out += (float(game.dice == i) for i in range(1, 7))
    out.append(min(game.sixes, 2) / 2)
    _add_outlook(out, game, seat, legal)
    return np.array(out, dtype=np.float32)


def _add_outlook(out: list[float], game: LudoGame, seat: int, legal) -> None:
    seats, blocks = game.seats, game.rules.blocks
    mine = game.tokens[seat]
    risk = exposure(seat, game.tokens, seats, blocks)
    for token, p in enumerate(mine):
        out += (
            risk[token], risk[token] * p / HOME,
            min(threat(seat, p, game.tokens, seats, blocks) / HOME, 1.0),
        )
        if token not in legal:
            out += (0.0,) * 6
            continue
        tokens, victims, end = after(game, token)
        lost = exposure(seat, tokens, seats, blocks)
        out += (
            end / HOME, lost[token], lost[token] * end / HOME,
            min(threat(seat, end, tokens, seats, blocks) / HOME, 1.0),
            min(sum(c * q for c, q in zip(lost, tokens[seat])) / HOME, 1.0),
            game.dice == 6 or bool(victims) or end == HOME,
        )
    out.append(min(sum(c * q for c, q in zip(risk, mine)) / HOME, 1.0))
