"""The rules, the value model's inputs and self-play, compiled with numba.

The rules repeat ludo_env/engine.py so that millions of games can be played
quickly. tests/test_fast.py checks that both give the same results.

A position is `tokens` (4 x 4 progress values), `present` (which seats play),
the seat to move next and the number of sixes it has rolled in a row.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from ludo_env.constants import SAFE_SQUARES, START_INDEX

START = np.array(START_INDEX, dtype=np.int64)
SAFE = np.zeros(52, dtype=np.bool_)
SAFE[list(SAFE_SQUARES)] = True
REACH = np.array([0.0] + [1 / 6] * 6 + [1 / 36] * 6)
FROM_BASE = np.array([0.0] + [1 / 36] * 6)

TOKEN_HIST = 56
BLOCK = 2 + TOKEN_HIST + 4 * 3 + 5  # one player's numbers
FEATURES = 4 * BLOCK + 4 + 2 + 1


@njit(cache=True)
def square_of(seat, p):
    if 1 <= p <= 51:
        return (START[seat] + p - 1) % 52
    return -1


@njit(cache=True)
def has_block(tokens, present, seat, square):
    if SAFE[square]:
        return False
    for other in range(4):
        if other != seat and present[other]:
            progress = (square - START[other]) % 52 + 1
            if progress <= 51:
                count = 0
                for t in range(4):
                    count += tokens[other, t] == progress
                if count >= 2:
                    return True
    return False


@njit(cache=True)
def can_move(tokens, present, seat, token, dice):
    start = tokens[seat, token]
    if start == 0:
        return dice == 6
    end = start + dice
    if end > 57:
        return False
    for p in range(start + 1, min(end, 51) + 1):
        if has_block(tokens, present, seat, square_of(seat, p)):
            return False
    return True


@njit(cache=True)
def apply_move(tokens, present, seat, token, dice):
    """Move in place. Returns (opponent tokens captured, new progress)."""
    start = tokens[seat, token]
    end = 1 if start == 0 else start + dice
    captured = 0
    square = square_of(seat, end)
    if square >= 0 and not SAFE[square]:
        for other in range(4):
            if other != seat and present[other]:
                for t in range(4):
                    if square_of(other, tokens[other, t]) == square:
                        tokens[other, t] = 0
                        captured += 1
    tokens[seat, token] = end
    return captured, end


@njit(cache=True)
def next_seat(present, seat):
    for i in range(1, 5):
        other = (seat + i) % 4
        if present[other]:
            return other
    return seat


@njit(cache=True)
def hit_chance(tokens, present, seat, square):
    escape = 1.0
    for other in range(4):
        if other == seat or not present[other]:
            continue
        ahead = (square - START[other]) % 52 + 1
        if ahead > 51:
            continue
        chance = 0.0
        for t in range(4):
            p = tokens[other, t]
            if p >= ahead:
                continue
            repeat = False
            for u in range(t):
                repeat = repeat or tokens[other, u] == p
            if repeat:
                continue
            if p == 0:
                if ahead - 1 <= 6:
                    chance += FROM_BASE[ahead - 1]
            elif ahead - p <= 12:
                chance += REACH[ahead - p]
        escape *= 1.0 - min(chance, 1.0)
    return 1.0 - escape


@njit(cache=True)
def player_blocks(tokens, present, out):
    """Describe each player in its own progress numbers. out: (4, BLOCK)."""
    out[:, :] = 0.0
    for seat in range(4):
        if not present[seat]:
            continue
        row = out[seat]
        order = np.sort(tokens[seat].copy())[::-1]
        total = loss = threat = 0.0
        safe_count = blocks = 0
        for i in range(4):
            p = order[i]
            square = square_of(seat, p)
            same = 0
            for u in range(4):
                same += order[u] == p
            paired = same >= 2
            risk = 0.0
            safe = p > 0 and (square < 0 or SAFE[square])
            if square >= 0 and not SAFE[square]:
                if not paired:
                    risk = hit_chance(tokens, present, seat, square)
                if paired and (i == 0 or order[i - 1] != p):
                    blocks += 1
            if p == 0:
                row[0] += 0.25
            elif p == 57:
                row[1] += 0.25
            else:
                row[1 + p] += 0.5
            base = 2 + TOKEN_HIST + 3 * i
            row[base] = p / 57
            row[base + 1] = risk
            row[base + 2] = 1.0 if safe else 0.0
            total += p
            loss += risk * p
            safe_count += safe
            if square >= 0:  # opponents' squares this token threatens next turn
                for other in range(4):
                    if other == seat or not present[other]:
                        continue
                    for t in range(4):
                        q = tokens[other, t]
                        target = square_of(other, q)
                        if target < 0 or SAFE[target]:
                            continue
                        gap = (target - square) % 52
                        if 1 <= gap <= 12 and p + gap <= 51:
                            threat += REACH[gap] * q
        tail = 2 + TOKEN_HIST + 12
        row[tail] = total / 228
        row[tail + 1] = loss / 57
        row[tail + 2] = threat / 57
        row[tail + 3] = safe_count / 4
        row[tail + 4] = blocks / 2


@njit(cache=True)
def assemble(blocks, present, view, mover, sixes, out):
    """The inputs as seen from `view`: players in turn order starting there."""
    for i in range(4):
        out[i * BLOCK:(i + 1) * BLOCK] = blocks[(view + i) % 4]
    tail = 4 * BLOCK
    out[tail:] = 0.0
    out[tail + (mover - view) % 4] = 1.0
    if sixes:
        out[tail + 4 + min(sixes, 2) - 1] = 1.0
    out[tail + 6] = 1.0 if present.sum() == 2 else 0.0


@njit(cache=True, fastmath=True)
def add_scaled(out, row, scale):
    for k in range(out.shape[0]):
        out[k] += scale * row[k]


@njit(cache=True, fastmath=True)
def forward(x, w1, b1, w2, b2, w3, b3):
    """Win probability for each row of x.

    Most inputs are zero, so each layer only adds up the weights of the others.
    This is faster here than a matrix product and needs no linear algebra library.
    """
    values = np.zeros(x.shape[0], dtype=np.float32)
    h1 = np.zeros(b1.shape[0], dtype=np.float32)
    h2 = np.zeros(b2.shape[0], dtype=np.float32)
    for i in range(x.shape[0]):
        h1[:] = b1
        for j in range(x.shape[1]):
            if x[i, j] != 0:
                add_scaled(h1, w1[j], x[i, j])
        h2[:] = b2
        for j in range(h1.shape[0]):
            if h1[j] > 0:
                add_scaled(h2, w2[j], h1[j])
        z = b3[0]
        for j in range(h2.shape[0]):
            z += max(h2[j], 0.0) * w3[j, 0]
        values[i] = 1.0 / (1.0 + np.exp(-z))
    return values


@njit(cache=True)
def move_values(tokens, present, seat, dice, sixes, legal, n, w1, b1, w2, b2, w3, b3):
    """Win chance for `seat` after each of the n legal moves."""
    x = np.zeros((n, FEATURES), dtype=np.float32)
    blocks = np.zeros((4, BLOCK), dtype=np.float32)
    won = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        after = tokens.copy()
        captured, end = apply_move(after, present, seat, legal[i], dice)
        home = 0
        for t in range(4):
            home += after[seat, t] == 57
        won[i] = home == 4
        again = not won[i] and (dice == 6 or captured > 0 or end == 57)
        mover = seat if again else next_seat(present, seat)
        player_blocks(after, present, blocks)
        assemble(blocks, present, seat, mover, sixes if again else 0, x[i])
    values = forward(x, w1, b1, w2, b2, w3, b3)
    for i in range(n):
        if won[i]:
            values[i] = 1.0
    return values


@njit(cache=True)
def self_play(games, two_player_share, epsilon, lam, keep, seed, w1, b1, w2, b2, w3, b3):
    """Play games with the current model and return training samples.

    Targets are TD(lambda) returns, built backwards from who really won.
    Returns inputs, targets, games played and total dice rolls.
    """
    np.random.seed(seed)
    capacity = games * 260
    xs = np.zeros((capacity, FEATURES), dtype=np.float32)
    ys = np.zeros(capacity, dtype=np.float32)
    used = total_rolls = 0
    max_states = 1500
    states = np.zeros((max_states, 4, BLOCK), dtype=np.float32)
    movers = np.zeros(max_states, dtype=np.int64)
    sixes_at = np.zeros(max_states, dtype=np.int64)
    legal = np.zeros(4, dtype=np.int64)
    present = np.zeros(4, dtype=np.bool_)
    scratch = np.zeros((1, FEATURES), dtype=np.float32)
    for _ in range(games):
        two = np.random.random() < two_player_share
        present[:] = True
        if two:
            present[1] = present[3] = False
        tokens = np.zeros((4, 4), dtype=np.int64)
        current = np.random.randint(4)
        if two:
            current = 2 * (current % 2)
        sixes = count = 0
        winner = -1
        for roll in range(5000):
            dice = np.random.randint(1, 7)
            total_rolls += 1
            sixes = sixes + 1 if dice == 6 else 0
            n = 0
            if sixes < 3:
                for t in range(4):
                    if can_move(tokens, present, current, t, dice):
                        same = False
                        for i in range(n):
                            same = same or tokens[current, legal[i]] == tokens[current, t]
                        if not same:
                            legal[n] = t
                            n += 1
            if n == 0:
                if dice != 6 or sixes == 3:
                    current = next_seat(present, current)
                    sixes = 0
                continue
            choice = 0
            if n > 1:
                if np.random.random() < epsilon:
                    choice = np.random.randint(n)
                else:
                    values = move_values(tokens, present, current, dice, sixes, legal, n,
                                         w1, b1, w2, b2, w3, b3)
                    choice = np.argmax(values)
            captured, end = apply_move(tokens, present, current, legal[choice], dice)
            home = 0
            for t in range(4):
                home += tokens[current, t] == 57
            if home == 4:
                winner = current
                break
            if not (dice == 6 or captured > 0 or end == 57):
                current = next_seat(present, current)
                sixes = 0
            if count < max_states:
                player_blocks(tokens, present, states[count])
                movers[count] = current
                sixes_at[count] = sixes
                count += 1
        if winner < 0:
            continue
        for view in range(4):
            if not present[view]:
                continue
            x = np.zeros((count, FEATURES), dtype=np.float32)
            for i in range(count):
                assemble(states[i], present, view, movers[i], sixes_at[i], x[i])
            values = forward(x, w1, b1, w2, b2, w3, b3)
            target = 1.0 if winner == view else 0.0
            for i in range(count - 1, -1, -1):
                if i < count - 1:
                    target = (1 - lam) * values[i + 1] + lam * target
                if used < capacity and np.random.random() < keep:
                    xs[used] = x[i]
                    ys[used] = target
                    used += 1
    return xs[:used], ys[:used], games, total_rolls
