"""The compiled rules must match the reference engine."""

import random

import numpy as np
import pytest

pytest.importorskip("numba")

from ludo_env import LudoGame  # noqa: E402
from ludo_env.outlook import exposure  # noqa: E402
from rl import fast  # noqa: E402


def arrays(game):
    return np.array(game.tokens, dtype=np.int64), np.array([s in game.seats for s in range(4)])


@pytest.mark.parametrize("players", [2, 3, 4])
def test_same_legal_moves_and_results_as_the_engine(players):
    for seed in range(25):
        game, rng = LudoGame(players, seed=seed), random.Random(seed)
        while not game.finished and game.rolls < 3000:
            game.roll()
            tokens, present = arrays(game)
            expected = [t for t in range(4) if game.can_move(game.current, t, game.dice)]
            if game.sixes == 3:
                expected = []
            else:
                got = [t for t in range(4) if fast.can_move(tokens, present, game.current, t, game.dice)]
                assert got == expected
            assert game.legal == expected
            if not expected:
                game.skip()
                continue
            token = rng.choice(expected)
            move_seat = game.current
            move = game.play(token)
            captured, end = fast.apply_move(tokens, present, move_seat, token, move.dice)
            assert end == move.end and captured == len(move.captured)
            assert np.array_equal(tokens, np.array(game.tokens))


def test_risk_matches_the_estimate_used_elsewhere():
    rng = random.Random(3)
    for _ in range(300):
        game = LudoGame(4, seed=0)
        game.tokens = [[rng.randint(0, 57) for _ in range(4)] for _ in range(4)]
        tokens, present = arrays(game)
        out = np.zeros((4, fast.BLOCK), dtype=np.float32)
        fast.player_blocks(tokens, present, out)
        for seat in range(4):
            risk = exposure(seat, game.tokens, game.seats, True)
            expected = sum(r * p for r, p in zip(risk, game.tokens[seat])) / 57
            assert out[seat, 2 + 56 + 12 + 1] == pytest.approx(expected, abs=1e-5)


def test_search_with_no_depth_is_the_plain_ai():
    from rl.load import load_policy
    from rl.search import SearchAgent, SearchSettings

    policy = load_policy("training/best_model/best_model.npz")
    game = LudoGame(4, seed=1)
    plain = SearchAgent(policy, SearchSettings(depth=0, margin=1.0))
    checked = 0
    while checked < 40:
        if not game.roll():
            game.skip()
            continue
        if len(game.legal) > 1:
            assert np.allclose(plain.scores(game), policy.win_chances(game, game.legal))
            assert plain.choose(game) == game.legal[int(policy.win_chances(game, game.legal).argmax())]
            checked += 1
        game.play(game.legal[0])


def test_search_looks_ahead_correctly():
    """One roll of look-ahead equals the same sum done with the reference engine."""
    from rl.load import load_policy
    from rl.search import expect, leaf

    weights = load_policy("training/best_model/best_model.npz").weights
    game = LudoGame(4, seed=0)
    game.tokens = [[10, 30, 0, 55], [5, 40, 0, 0], [20, 0, 0, 0], [50, 8, 0, 0]]
    tokens, present = arrays(game)
    total = 0.0
    for dice in range(1, 7):
        g = LudoGame(4, seed=0)
        g.tokens, g.current = [list(r) for r in game.tokens], 1
        legal = g.roll(dice)
        if not legal:
            g.skip()
        else:
            options = []
            for t in legal:
                trial = LudoGame(4, seed=0)
                trial.tokens, trial.current = [list(r) for r in g.tokens], 1
                trial.roll(dice)
                trial.play(t)
                after, _ = arrays(trial)
                options.append((leaf(after, present, 1, trial.current, trial.sixes, weights), t))
            g.play(max(options)[1])
        after, _ = arrays(g)
        total += leaf(after, present, 0, g.current, g.sixes, weights)
    assert expect(tokens, present, 0, 1, 0, 1, weights) == pytest.approx(total / 6, abs=1e-5)


def test_a_third_six_is_lost_in_the_search():
    from rl.load import load_policy
    from rl.search import expect, leaf

    weights = load_policy("training/best_model/best_model.npz").weights
    game = LudoGame(4, seed=0)  # everyone in base: only a six does anything
    tokens, present = arrays(game)
    value = expect(tokens, present, 0, 0, 2, 1, weights)
    passed = leaf(tokens, present, 0, 1, 0, weights)
    assert value == pytest.approx(passed, abs=1e-6)
