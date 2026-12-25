"""The Gymnasium side: API, masks, rewards, self-play plumbing, full games."""

import warnings

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

import ludo_env  # noqa: F401  registers Ludo-v0
from ludo_env import HeuristicAgent, LudoEnv, LudoGame, ModelAgent, Move, RandomAgent, RewardConfig
from ludo_env.constants import HOME, START_INDEX
from ludo_env.observation import BASIC_SIZE, GLOBAL_FEATURES, OBS_SIZE, OWN_FEATURES, encode
from ludo_env.rewards import move_reward


def play_episode(env, seed, rng):
    env.reset(seed=seed)
    trace = []
    while True:
        action = int(rng.choice(np.flatnonzero(env.action_masks())))
        obs, reward, terminated, truncated, info = env.step(action)
        trace.append((obs.copy(), reward))
        if terminated or truncated:
            return trace, info


@pytest.mark.parametrize("players", [2, 3, 4])
def test_gymnasium_checker(players):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check_env(LudoEnv(num_players=players), skip_render_check=True)


def test_registered_with_gymnasium():
    env = gym.make("Ludo-v0", num_players=2)
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_SIZE,) and info["action_mask"].any()


@pytest.mark.parametrize("players", [2, 3, 4])
def test_full_games_keep_every_invariant(players):
    env = LudoEnv(num_players=players, opponents=HeuristicAgent())
    rng = np.random.default_rng(0)
    for seed in range(60):
        env.reset(seed=seed)
        done = False
        while not done:
            assert env.game.current == env.seat
            legal = np.flatnonzero(env.action_masks())
            assert len({env.game.tokens[env.seat][t] for t in legal}) > 1
            obs, _, terminated, truncated, info = env.step(rng.choice(legal))
            assert env.observation_space.contains(obs)
            assert all(0 <= p <= HOME for row in env.game.tokens for p in row)
            done = terminated or truncated
        assert terminated and not info["illegal_action"]
        assert env.game.tokens[info["winner"]] == [HOME] * 4


def test_same_seed_same_game():
    runs = [play_episode(LudoEnv(), 7, np.random.default_rng(1))[0] for _ in range(2)]
    assert len(runs[0]) == len(runs[1])
    for (obs_a, r_a), (obs_b, r_b) in zip(*runs):
        assert np.array_equal(obs_a, obs_b) and r_a == r_b


def test_observation_is_the_same_from_every_seat():
    """Turning the whole board must not change what the agent sees."""
    base = [[5, 0, 22, 53], [3, 3, 0, 57], [40, 0, 0, 0], [9, 14, 51, 0]]
    seen = []
    for turn in range(4):
        g = LudoGame(4, seed=0)
        g.tokens = [base[(s - turn) % 4] for s in range(4)]
        g.current = turn
        g.roll(4)
        seen.append(encode(g, turn))
    for other in seen[1:]:
        assert np.allclose(seen[0], other)


def test_circular_distance_crosses_the_seam():
    """Blue on track square 51 is one behind red on square 0."""
    g = LudoGame(4, seed=0)
    g.tokens = [[2, 0, 0, 0], [0] * 4, [0] * 4, [13, 0, 0, 0]]
    assert (START_INDEX[3] + 13 - 1) % 52 == 51
    g.current = 0
    g.roll(3)
    own = dict(zip(OWN_FEATURES, encode(g, 0)))
    assert own["dist_enemy_behind"] == pytest.approx(2 / 26)
    assert own["danger_now"] == pytest.approx(1 / 4)


def test_dice_is_in_the_observation():
    g = LudoGame(4, seed=0)
    g.roll(3)
    dice = encode(g, g.current)[BASIC_SIZE - len(GLOBAL_FEATURES):][:6]
    assert dice.tolist() == [0, 0, 1, 0, 0, 0]


def test_illegal_action_is_punished_but_does_not_crash():
    env = LudoEnv()
    for seed in range(200):
        env.reset(seed=seed)
        wrong = np.flatnonzero(~env.action_masks())
        if len(wrong):
            assert env.step(int(wrong[0]))[4]["illegal_action"]
            return
    pytest.fail("no position with an illegal action was found")


def test_rewards():
    cfg = RewardConfig()
    late = Move(0, 0, 3, 10, 13, captured=((1, 0, 50),))
    early = Move(0, 0, 3, 10, 13, captured=((1, 0, 2),))
    assert move_reward(late, 0, cfg) > move_reward(early, 0, cfg) > 0
    assert move_reward(late, 1, cfg) < move_reward(early, 1, cfg) < 0
    assert move_reward(late, 2, cfg) == 0


def test_a_model_can_play_itself():
    class FirstLegal:
        def predict(self, obs, action_masks=None, deterministic=True):
            assert obs.shape == (OBS_SIZE,)
            return np.argmax(action_masks), None

    model = FirstLegal()
    env = LudoEnv(opponents=ModelAgent(model, "Self"))
    obs, info = env.reset(seed=3)
    done = False
    while not done:
        action, _ = model.predict(obs, action_masks=info["action_mask"])
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
    assert info["winner"] is not None


def test_opponents_can_be_swapped():
    env = LudoEnv()
    env.set_opponents([RandomAgent(), HeuristicAgent(), RandomAgent()])
    env.reset(seed=0, options={"seat": 1})
    assert env.seat == 1 and isinstance(env.players[3], HeuristicAgent)
    with pytest.raises(ValueError):
        env.set_opponents([RandomAgent()])


def test_heuristic_beats_random():
    env = LudoEnv(num_players=2, opponents=RandomAgent())
    agent, wins = HeuristicAgent(), 0
    for seed in range(200):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(agent.choose(env.game))
            done = terminated or truncated
        wins += info["winner"] == info["seat"]
    assert wins > 120


def test_no_render_mode_never_loads_pygame():
    import subprocess
    import sys

    code = (
        "import sys; from ludo_env import LudoEnv; e = LudoEnv(); e.reset(seed=0);"
        "assert 'pygame' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
