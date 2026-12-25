"""Layout and animation, checked without a window."""

import math
import random
from itertools import combinations

import numpy as np

from ludo_env import HeuristicAgent, LudoEnv
from ludo_env.constants import HOME, SAFE_SQUARES
from ludo_env.render import art, layout
from ludo_env.render.renderer import LudoRenderer


def assert_apart(spots):
    for (ka, (xa, ya, ra)), (kb, (xb, yb, rb)) in combinations(spots.items(), 2):
        assert math.hypot(xa - xb, ya - yb) >= ra + rb, f"{ka} overlaps {kb}"


def test_track_is_a_closed_loop_with_corners():
    assert len(set(layout.TRACK)) == 52
    for a, b in zip(layout.TRACK, layout.TRACK[1:] + layout.TRACK[:1]):
        assert max(abs(a[0] - b[0]), abs(a[1] - b[1])) == 1
    assert {layout.TRACK[i] for i in SAFE_SQUARES} == {
        (1, 6), (8, 1), (13, 8), (6, 13), (6, 2), (12, 6), (8, 12), (2, 8)
    }


def test_shared_cells_shrink_and_stay_inside():
    radii = []
    for n in range(1, 17):
        spots = layout.share_cell(n)
        assert_apart(dict(enumerate(spots)))
        assert all(abs(x) + r <= 0.5 and abs(y) + r <= 0.5 for x, y, r in spots)
        radii.append(spots[0][2])
    assert radii == sorted(radii, reverse=True) and radii[1] < radii[0]


def test_tokens_never_overlap_in_random_positions():
    rng = random.Random(0)
    for _ in range(3000):
        # Few distinct values, so that crowded squares and full homes are common.
        pool = [0, HOME, 1, 9, 14, 22, 27, 35, 40, 48, rng.randint(1, 56)]
        tokens = [[rng.choice(pool) for _ in range(4)] for _ in range(4)]
        assert_apart(layout.arrange(tokens, (0, 1, 2, 3)))


def test_animated_game_ends_where_the_engine_does():
    frames = 0

    class Checked(LudoRenderer):
        def animate_move(self, game, move):
            super().animate_move(game, move)
            assert self.tokens == game.tokens
            assert self.spots == layout.arrange(game.tokens, game.seats)
            assert_apart(self.spots)

    def count(_):
        nonlocal frames
        frames += 1

    # High speed means few frames per animation, so a whole game stays quick.
    renderer = Checked(headless=True, speed=12, frame_sink=count)
    env = LudoEnv(render_mode="human", num_players=2, opponents=HeuristicAgent(), renderer=renderer)
    agent = HeuristicAgent()
    env.reset(seed=1)
    done = False
    while not done:
        _, _, terminated, truncated, _ = env.step(agent.choose(env.game))
        done = terminated or truncated
    assert frames > 200 and renderer.banner


def test_rgb_array():
    env = LudoEnv(render_mode="rgb_array")
    env.reset(seed=0)
    frame = env.render()
    assert frame.shape == (art.HEIGHT, art.WIDTH, 3) and frame.dtype == np.uint8
    assert frame.std() > 10
    env.close()
