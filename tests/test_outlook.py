"""The estimated odds, checked against dice actually rolled."""

import pytest

from ludo_env import LudoGame
from ludo_env.outlook import after, exposure, hit_chance, threat


def simulate(tokens, trials=20_000):
    """How often red's token 0 is captured by green moving its token 0."""
    g, hits = LudoGame(4, seed=1), 0
    for _ in range(trials):
        g.tokens = [list(t) for t in tokens]
        g.current, g.sixes, g.finished = 1, 0, []
        while g.current == 1 and g.tokens[0][0]:
            legal = g.roll()
            if legal:
                # Prefer the capture, as the estimate assumes.
                best = max(legal, key=lambda t: len(after(g, t)[1]))
                g.play(best)
            else:
                g.skip()
        hits += g.tokens[0][0] == 0
    return hits / trials


@pytest.mark.parametrize("green", [18, 15, 11])  # 4, 7 and 11 squares behind
def test_hit_chance_matches_simulation(green):
    tokens = [[35, 0, 0, 0], [green, 57, 57, 57], [0] * 4, [0] * 4]
    estimate = exposure(0, tokens, (0, 1, 2, 3), True)[0]
    assert estimate == pytest.approx(simulate(tokens), abs=0.02)


def test_safe_blocked_and_unreachable_tokens_run_no_risk():
    seats = (0, 1, 2, 3)
    assert exposure(0, [[22, 0, 0, 0], [7, 0, 0, 0], [0] * 4, [0] * 4], seats, True)[0] == 0
    pair = [[24, 24, 0, 0], [8, 0, 0, 0], [0] * 4, [0] * 4]
    assert exposure(0, pair, seats, True)[0] == 0 and exposure(0, pair, seats, False)[0] > 0
    # Green on its last square turns into its home column and never reaches red's 14.
    assert hit_chance(0, 13, [[14, 0, 0, 0], [50, 57, 57, 57], [57] * 4, [57] * 4], seats) == 0


def test_threat_counts_the_squares_at_stake():
    tokens = [[14, 0, 0, 0], [3, 0, 0, 0], [0] * 4, [0] * 4]
    assert threat(0, 14, tokens, (0, 1, 2, 3), True) == pytest.approx(3 / 6)


def test_after_does_not_touch_the_game():
    g = LudoGame(4, seed=0)
    g.tokens = [[14, 0, 0, 0], [3, 0, 0, 0], [0] * 4, [0] * 4]
    g.current = 0
    g.roll(2)
    tokens, victims, end = after(g, 0)
    assert tokens[1][0] == 0 and end == 16 and victims == [(1, 0, 3)]
    assert g.tokens[1][0] == 3 and g.tokens[0][0] == 14
