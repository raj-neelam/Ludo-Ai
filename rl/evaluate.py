"""Win rates over many games, spread across CPU cores."""

from __future__ import annotations

import math
from concurrent.futures import Executor

from ludo_env import AdvancedHeuristicAgent, HeuristicAgent, LudoEnv, RandomAgent

from .load import load_agent, load_policy

BOTS = {"advanced": AdvancedHeuristicAgent, "heuristic": HeuristicAgent, "random": RandomAgent}


def make_agent(spec: str):
    """'heuristic', 'random', or the path of a saved .npz policy."""
    if spec.startswith("search:"):  # look-ahead on top of a saved value model
        from .search import SearchAgent

        return SearchAgent(load_policy(spec[len("search:"):]))
    return BOTS[spec]() if spec in BOTS else load_agent(spec)


def play_games(job: tuple[str, str, int, int, int]) -> int:
    """Games won by `player` against copies of `opponent`."""
    player, opponent, players, first_seed, games = job
    agent = make_agent(player)
    env = LudoEnv(num_players=players, opponents=make_agent(opponent))
    wins = 0
    for seed in range(first_seed, first_seed + games):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(agent.choose(env.game))
            done = terminated or truncated
        wins += info["winner"] == info["seat"]
    return wins


def win_rate(pool: Executor, player: str, opponent: str, players: int, games: int, seed: int = 10**6) -> float:
    chunk = 50
    jobs = [(player, opponent, players, seed + i, min(chunk, games - i)) for i in range(0, games, chunk)]
    return sum(pool.map(play_games, jobs)) / games


def margin(rate: float, games: int) -> float:
    """Half-width of the 95% confidence interval."""
    return 1.96 * math.sqrt(rate * (1 - rate) / games)
