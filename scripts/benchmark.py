"""How fast is the env without rendering? One process, then one per CPU core."""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ludo_env import HeuristicAgent, LudoEnv, RandomAgent  # noqa: E402


def run(job: tuple[int, float, str]) -> tuple[int, int, int]:
    seed, seconds, opponent = job
    env = LudoEnv(opponents=HeuristicAgent() if opponent == "heuristic" else RandomAgent())
    rng = np.random.default_rng(seed)
    env.reset(seed=seed)
    steps = rolls = games = 0
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        _, _, terminated, truncated, info = env.step(rng.choice(np.flatnonzero(env.action_masks())))
        steps += 1
        if terminated or truncated:
            games += 1
            rolls += info["rolls"]
            env.reset()
    return steps, rolls, games


def main() -> None:
    seconds = 4.0
    cores = mp.cpu_count()
    for opponent in ("random", "heuristic"):
        for workers in (1, cores):
            with mp.Pool(workers) as pool:
                results = pool.map(run, [(i, seconds, opponent) for i in range(workers)])
            steps, rolls, games = (sum(column) for column in zip(*results))
            print(
                f"{opponent:9}  {workers} process(es): {steps / seconds:8,.0f} decisions/s"
                f"  {rolls / seconds:8,.0f} dice rolls/s  {games / seconds:6,.1f} games/s"
                f"  {steps / max(games, 1):5.0f} decisions/game"
            )


if __name__ == "__main__":
    main()
