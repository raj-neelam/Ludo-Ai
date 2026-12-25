"""Look ahead before moving: every dice roll, then every player's best reply.

This is expectimax, the form of minimax for games with dice. A position is worth
the average, over the six possible rolls, of what happens when the player to
roll picks the move that is best for itself. The value network scores the
positions where the search stops. A six rolls again and a third six in a row is
lost, exactly as in the game.

Alpha-beta cut-offs need two players and no dice, so weak moves are pruned
first instead: only moves the network already rates close to the best one are
searched deeper.

depth 0 is the plain AI. depth 1 also looks at the next roll, depth 2 at the
next two rolls, and so on. Each level costs about 15 times more time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ludo_env.engine import LudoGame

from . import fast
from .fast import BLOCK, FEATURES


@njit(cache=True)
def leaf(tokens, present, me, mover, sixes, weights):
    """The network's win chance for `me`, with `mover` about to roll."""
    x = np.zeros((1, FEATURES), dtype=np.float32)
    blocks = np.zeros((4, BLOCK), dtype=np.float32)
    fast.player_blocks(tokens, present, blocks)
    fast.assemble(blocks, present, me, mover, sixes, x[0])
    return fast.forward(x, *weights)[0]


@njit(cache=True)
def distinct_moves(tokens, present, seat, dice, legal):
    """Tokens that can move, counting tokens on one square once."""
    n = 0
    for t in range(4):
        if fast.can_move(tokens, present, seat, t, dice):
            same = False
            for i in range(n):
                same = same or tokens[seat, legal[i]] == tokens[seat, t]
            if not same:
                legal[n] = t
                n += 1
    return n


@njit(cache=True)
def is_home(tokens, seat):
    return tokens[seat, 0] + tokens[seat, 1] + tokens[seat, 2] + tokens[seat, 3] == 4 * 57


@njit(cache=True)
def expect(tokens, present, me, mover, sixes, depth, weights):
    """Win chance for `me` when `mover` is about to roll, looking `depth` rolls ahead.

    Positions are expanded one roll at a time. All positions the same number of
    rolls away are equally likely as dice go, so no recursion is needed (numba
    cannot safely cache recursive functions).
    """
    boards = np.zeros((1, 4, 4), dtype=np.int64)
    boards[0] = tokens
    movers = np.full(1, mover)
    runs = np.full(1, sixes)
    count, total, share = 1, 0.0, 1.0
    legal = np.zeros(4, dtype=np.int64)
    for _ in range(depth):
        share /= 6
        next_boards = np.zeros((count * 6, 4, 4), dtype=np.int64)
        next_movers = np.zeros(count * 6, dtype=np.int64)
        next_runs = np.zeros(count * 6, dtype=np.int64)
        made = 0
        for i in range(count):
            seat = movers[i]
            for dice in range(1, 7):
                run = runs[i] + 1 if dice == 6 else 0
                n = distinct_moves(boards[i], present, seat, dice, legal) if run < 3 else 0
                after = next_boards[made]
                after[:, :] = boards[i]
                again = run == 1 or run == 2  # a six with nothing to move
                if n > 0:
                    choice = 0
                    if n > 1:  # the player to move takes what is best for itself
                        values = fast.move_values(boards[i], present, seat, dice, run, legal, n, *weights)
                        choice = np.argmax(values)
                    captured, end = fast.apply_move(after, present, seat, legal[choice], dice)
                    if is_home(after, seat):
                        total += share if seat == me else 0.0
                        continue
                    again = dice == 6 or captured > 0 or end == 57
                next_movers[made] = seat if again else fast.next_seat(present, seat)
                next_runs[made] = run if again else 0
                made += 1
        boards, movers, runs, count = next_boards, next_movers, next_runs, made
    for i in range(count):
        total += share * leaf(boards[i], present, me, movers[i], runs[i], weights)
    return total


@njit(cache=True)
def search_values(tokens, present, seat, dice, sixes, legal, n, depth, margin, capture, risk, weights):
    """A score for each of the n legal moves. The highest is played.

    margin: moves this far below the network's favourite are not searched.
    capture, risk: extra weight on squares taken from opponents and on squares
    expected to be lost, on top of what the network already knows.
    """
    static = fast.move_values(tokens, present, seat, dice, sixes, legal, n, *weights)
    scores = np.full(n, -1e9)
    best = static.max()
    blocks = np.zeros((4, BLOCK), dtype=np.float32)
    for i in range(n):
        if static[i] < best - margin:
            continue
        after = tokens.copy()
        captured, end = fast.apply_move(after, present, seat, legal[i], dice)
        if is_home(after, seat):
            scores[i] = 2.0
            continue
        if depth == 0:
            value = static[i] * 1.0
        elif dice == 6 or captured > 0 or end == 57:
            value = expect(after, present, seat, seat, sixes, depth, weights)
        else:
            value = expect(after, present, seat, fast.next_seat(present, seat), 0, depth, weights)
        if capture != 0 and captured > 0:
            taken = 0
            for other in range(4):
                for t in range(4):
                    if other != seat and after[other, t] == 0:
                        taken += tokens[other, t]
            value += capture * taken / 57
        if risk != 0:
            fast.player_blocks(after, present, blocks)
            value -= risk * blocks[seat, 2 + 56 + 12 + 1]
        scores[i] = value
    return scores


@njit(cache=True)
def duel(games, first_seed, players, a, b, weights):
    """Games won by player `a` (one seat) against copies of player `b`.

    a and b are (depth, margin, capture, risk). The seat of `a` rotates.
    """
    wins = 0
    present = np.zeros(4, dtype=np.bool_)
    legal = np.zeros(4, dtype=np.int64)
    for g in range(games):
        np.random.seed(first_seed + g)
        present[:] = True
        if players == 2:
            present[1] = present[3] = False
        elif players == 3:
            present[3] = False
        hero = (0, 2, 1, 3)[g % players] if players != 3 else g % 3
        current = np.random.randint(players)
        if players == 2:
            current *= 2
        tokens = np.zeros((4, 4), dtype=np.int64)
        sixes = 0
        for roll in range(5000):
            dice = np.random.randint(1, 7)
            sixes = sixes + 1 if dice == 6 else 0
            n = distinct_moves(tokens, present, current, dice, legal) if sixes < 3 else 0
            if n == 0:
                if dice != 6 or sixes == 3:
                    current = fast.next_seat(present, current)
                    sixes = 0
                continue
            choice = 0
            if n > 1:
                depth, margin, capture, risk = a if current == hero else b
                scores = search_values(tokens, present, current, dice, sixes, legal, n,
                                       depth, margin, capture, risk, weights)
                choice = np.argmax(scores)
            captured, end = fast.apply_move(tokens, present, current, legal[choice], dice)
            if is_home(tokens, current):
                wins += current == hero
                break
            if not (dice == 6 or captured > 0 or end == 57):
                current = fast.next_seat(present, current)
                sixes = 0
    return wins


@dataclass(frozen=True)
class SearchSettings:
    depth: int = 2
    margin: float = 0.08
    capture: float = 0.0
    risk: float = 0.0

    def tuple(self):
        return (int(self.depth), float(self.margin), float(self.capture), float(self.risk))


class SearchAgent:
    """The value network plus look-ahead."""

    def __init__(self, policy, settings: SearchSettings | None = None, name: str = "Search AI"):
        self.policy, self.settings, self.name = policy, settings or SearchSettings(), name

    def scores(self, game: LudoGame) -> np.ndarray:
        tokens = np.array(game.tokens, dtype=np.int64)
        present = np.array([s in game.seats for s in range(4)])
        legal = np.array(game.legal, dtype=np.int64)
        depth, margin, capture, risk = self.settings.tuple()
        return search_values(tokens, present, game.current, game.dice, game.sixes, legal, len(legal),
                             depth, margin, capture, risk, self.policy.weights)

    def choose(self, game: LudoGame) -> int:
        return game.legal[int(self.scores(game).argmax())]
