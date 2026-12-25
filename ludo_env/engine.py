"""Ludo rules. Pure Python, with no Gymnasium, numpy or rendering."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .constants import (
    BASE,
    HOME,
    LAST_TRACK,
    NUM_TOKENS,
    SAFE_SQUARES,
    SEATS,
    START,
    START_INDEX,
    TRACK_LEN,
    track_index,
)


@dataclass(frozen=True)
class Rules:
    """Ludo King classic rules, with the disputed one as a switch."""

    # Two tokens of one colour on an ordinary square stop opponents from
    # landing on or passing that square. Safe squares never block.
    blocks: bool = True


@dataclass(frozen=True)
class Move:
    """What one move did. The reward function and renderer both read this."""

    seat: int
    token: int
    dice: int
    start: int
    end: int
    captured: tuple[tuple[int, int, int], ...] = ()  # (seat, token, old progress)
    extra_roll: bool = False

    @property
    def left_base(self) -> bool:
        return self.start == BASE

    @property
    def reached_home(self) -> bool:
        return self.end == HOME


class LudoGame:
    """One game. The caller loops: roll(), then play(token) or skip()."""

    def __init__(self, num_players: int = 4, rules: Rules | None = None, seed: int | None = None):
        if num_players not in SEATS:
            raise ValueError("num_players must be 2, 3 or 4")
        self.rules = rules or Rules()
        self.seats = SEATS[num_players]
        self.reset(seed)

    def reset(self, seed: int | None = None) -> None:
        self.rng = random.Random(seed)
        self.tokens = [[BASE] * NUM_TOKENS for _ in range(4)]
        self.current = self.rng.choice(self.seats)
        self.dice = 0
        self.sixes = 0
        self.legal: list[int] = []
        self.finished: list[int] = []  # seats in finishing order
        self.rolls = 0

    # -- queries ---------------------------------------------------------

    @property
    def winner(self) -> int | None:
        return self.finished[0] if self.finished else None

    def has_block(self, seat: int, square: int) -> bool:
        """Does an opponent of `seat` hold a block on this track square?"""
        if not self.rules.blocks or square in SAFE_SQUARES:
            return False
        for other in self.seats:
            if other != seat:
                progress = (square - START_INDEX[other]) % TRACK_LEN + 1
                if progress <= LAST_TRACK and self.tokens[other].count(progress) >= 2:
                    return True
        return False

    def can_move(self, seat: int, token: int, dice: int) -> bool:
        start = self.tokens[seat][token]
        if start == BASE:
            return dice == 6
        end = start + dice
        if end > HOME:  # home needs the exact number
            return False
        if self.rules.blocks:
            for progress in range(start + 1, min(end, LAST_TRACK) + 1):
                if self.has_block(seat, track_index(seat, progress)):
                    return False
        return True

    def victims(self, seat: int, end: int) -> list[tuple[int, int, int]]:
        """Opponent tokens that a token of `seat` landing on `end` captures."""
        square = track_index(seat, end)
        if square < 0 or square in SAFE_SQUARES:
            return []
        return [
            (other, i, p)
            for other in self.seats
            if other != seat
            for i, p in enumerate(self.tokens[other])
            if track_index(other, p) == square
        ]

    # -- transitions -----------------------------------------------------

    def roll(self, value: int | None = None) -> list[int]:
        """Roll the dice and return the tokens that may move.

        `value` forces the number, for tests and scripted positions.
        """
        self.dice = value or self.rng.randint(1, 6)
        self.rolls += 1
        self.sixes = self.sixes + 1 if self.dice == 6 else 0
        if self.sixes == 3:  # third six in a row: the turn is lost
            self.legal = []
        else:
            seat = self.current
            self.legal = [t for t in range(NUM_TOKENS) if self.can_move(seat, t, self.dice)]
        return self.legal

    def play(self, token: int) -> Move:
        """Move a token by the current dice, capture, and pass the turn on."""
        if token not in self.legal:
            raise ValueError(f"token {token} cannot move; legal: {self.legal}")
        seat, dice, mine = self.current, self.dice, self.tokens[self.current]
        start = mine[token]
        end = START if start == BASE else start + dice

        captured = tuple(self.victims(seat, end))
        for other, i, _ in captured:
            self.tokens[other][i] = BASE
        mine[token] = end

        done = end == HOME and all(p == HOME for p in mine)
        if done:
            self.finished.append(seat)
        extra = not done and (dice == 6 or bool(captured) or end == HOME)
        self.legal = []
        if not extra:
            self._next_player()
        return Move(seat, token, dice, start, end, captured, extra)

    def skip(self) -> None:
        """No legal move. A six still earns another roll, a third six does not."""
        if self.legal:
            raise ValueError("a legal move exists and must be played")
        if self.dice != 6 or self.sixes == 3:
            self._next_player()

    def _next_player(self) -> None:
        self.sixes = 0
        if len(self.finished) == len(self.seats):
            return
        i = self.seats.index(self.current)
        while True:
            i = (i + 1) % len(self.seats)
            if self.seats[i] not in self.finished:
                self.current = self.seats[i]
                return
