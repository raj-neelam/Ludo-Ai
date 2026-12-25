"""Where everything sits, in board cells (x to the right, y down, 15 x 15).

Nothing here draws, so the no-overlap rule can be tested without a window.
"""

from __future__ import annotations

import math
from collections import defaultdict

from ..constants import BASE, HOME, LAST_TRACK, track_index

FULL_RADIUS = 0.36  # a token that has a square to itself
HOME_RADIUS = 0.26

# Shared track as (col, row), clockwise from red's start square.
TRACK = (
    [(c, 6) for c in range(1, 6)] + [(6, r) for r in range(5, -1, -1)] + [(7, 0)]
    + [(8, r) for r in range(0, 6)] + [(c, 6) for c in range(9, 15)] + [(14, 7)]
    + [(c, 8) for c in range(14, 8, -1)] + [(8, r) for r in range(9, 15)] + [(7, 14)]
    + [(6, r) for r in range(14, 8, -1)] + [(c, 8) for c in range(5, -1, -1)] + [(0, 7), (0, 6)]
)
HOME_COLUMN = (
    [(c, 7) for c in range(1, 6)],
    [(7, r) for r in range(1, 6)],
    [(c, 7) for c in range(13, 8, -1)],
    [(7, r) for r in range(13, 8, -1)],
)
YARD = ((0, 0), (9, 0), (9, 9), (0, 9))  # top-left cell of each 6 x 6 yard
OUTWARD = ((-1, 0), (0, -1), (1, 0), (0, 1))  # centre towards each home triangle
NEST_OFFSET = 1.3

Spot = tuple[float, float, float]  # x, y, radius


def yard_center(seat: int) -> tuple[float, float]:
    return YARD[seat][0] + 3.0, YARD[seat][1] + 3.0


def nest(seat: int, token: int) -> tuple[float, float]:
    x, y = yard_center(seat)
    return x + (NEST_OFFSET if token % 2 else -NEST_OFFSET), y + (NEST_OFFSET if token > 1 else -NEST_OFFSET)


def home_spot(seat: int, rank: int) -> Spot:
    """Finished tokens: three along the outer edge of the triangle, one behind."""
    along, depth = ((0.0, 0.34), (-0.7, 0.34), (0.7, 0.34), (0.0, 0.92))[rank]
    ox, oy = OUTWARD[seat]
    return (
        7.5 + ox * (1.5 - depth) - oy * along,
        7.5 + oy * (1.5 - depth) + ox * along,
        HOME_RADIUS,
    )


def cell_of(seat: int, progress: int) -> tuple[int, int]:
    if progress <= LAST_TRACK:
        return TRACK[track_index(seat, progress)]
    return HOME_COLUMN[seat][progress - LAST_TRACK - 1]


def share_cell(n: int) -> list[Spot]:
    """Split one cell between n tokens: offsets from its centre, and a radius."""
    if n == 1:
        return [(0.0, 0.0, FULL_RADIUS)]
    cols = math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    pitch = 0.92 / cols
    radius = pitch * 0.46
    spots = []
    for i in range(n):
        row, col = divmod(i, cols)
        in_row = min(cols, n - row * cols)
        spots.append(((col - (in_row - 1) / 2) * pitch, (row - (rows - 1) / 2) * pitch, radius))
    return spots


def arrange(tokens: list[list[int]], seats) -> dict[tuple[int, int], Spot]:
    """Resting place and size of every token. No two of them overlap."""
    spots: dict[tuple[int, int], Spot] = {}
    cells = defaultdict(list)
    for seat in seats:
        for token, progress in enumerate(tokens[seat]):
            if progress == BASE:
                spots[seat, token] = (*nest(seat, token), FULL_RADIUS)
            elif progress == HOME:
                spots[seat, token] = home_spot(seat, tokens[seat][:token].count(HOME))
            else:
                cells[cell_of(seat, progress)].append((seat, token))
    for (col, row), group in cells.items():
        for key, (dx, dy, radius) in zip(group, share_cell(len(group))):
            spots[key] = (col + 0.5 + dx, row + 0.5 + dy, radius)
    return spots
