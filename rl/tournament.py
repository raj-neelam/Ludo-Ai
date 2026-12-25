"""Search AI against the plain AI (or another search setting), on all cores.

    python -m rl.tournament --depth 2 --games 4000
"""

from __future__ import annotations

import argparse
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from rl.load import load_policy
from rl.search import SearchSettings, duel

MODEL = Path(__file__).resolve().parent.parent / "training" / "best_model" / "best_model.npz"
PLAIN = (0, 1.0, 0.0, 0.0)


def _chunk(job):
    games, seed, players, a, b = job
    return duel(games, seed, players, a, b, load_policy(MODEL).weights)


def rate(pool, a, b, players: int, games: int, seed: int = 40_000_000, chunk: int = 100) -> float:
    jobs = [(min(chunk, games - i), seed + i, players, a, b) for i in range(0, games, chunk)]
    return sum(pool.map(_chunk, jobs)) / games


def margin_of(p: float, games: int) -> float:
    return 1.96 * math.sqrt(p * (1 - p) / games)


def executor() -> ProcessPoolExecutor:
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    return ProcessPoolExecutor(mp_context=get_context("spawn"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--depth", type=int, default=SearchSettings.depth)
    parser.add_argument("--margin", type=float, default=SearchSettings.margin)
    parser.add_argument("--capture", type=float, default=0.0)
    parser.add_argument("--risk", type=float, default=0.0)
    parser.add_argument("--games", type=int, default=4000)
    args = parser.parse_args()
    a = SearchSettings(args.depth, args.margin, args.capture, args.risk).tuple()
    with executor() as pool:
        for players in (4, 2):
            p = rate(pool, a, PLAIN, players, args.games)
            print(f"{players} players: {p:.2%} +/- {margin_of(p, args.games):.2%}"
                  f"   (equal player {1 / players:.0%})", flush=True)


if __name__ == "__main__":
    main()
