"""What has the model learned? Win rates and playing habits next to the heuristic bot.

    python scripts/analyze.py
    python scripts/analyze.py --model models/ludo_best.npz --games 2000
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ludo_env import LudoEnv  # noqa: E402
from ludo_env.constants import BASE, HOME, SAFE_SQUARES, START, track_index  # noqa: E402
from ludo_env.observation import danger, enemy_tokens  # noqa: E402
from rl.evaluate import make_agent, margin, win_rate  # noqa: E402

HABITS = {
    "capture": "Takes a capture",
    "home": "Brings a token home",
    "leave": "Brings a token out on a 6",
    "safe": "Moves onto a safe square",
    "block": "Forms a block",
    "escape": "Moves a token that is in danger",
    "avoid": "Avoids landing in danger",
    "leave_safe": "Moves a token off a safe square",
    "front": "Moves its leading token",
    "back": "Moves its rearmost token on the board",
}


def traits(game, token: int, enemies) -> set[str]:
    """Which habits moving this token would be an example of."""
    seat, row = game.current, game.tokens[game.current]
    p = row[token]
    end = START if p == BASE else p + game.dice
    here, there = track_index(seat, p), track_index(seat, end)
    victims = game.victims(seat, end)
    out = [row[t] for t in game.legal if row[t] != BASE]
    shielded = game.rules.blocks and there not in SAFE_SQUARES and end in row
    found = {
        "capture": bool(victims),
        "home": end == HOME,
        "leave": p == BASE,
        "safe": p != BASE and there in SAFE_SQUARES,
        "block": there >= 0 and shielded,
        "escape": not (game.rules.blocks and row.count(p) > 1) and danger(here, enemies) > 0,
        "avoid": shielded or danger(there, enemies, there if victims else -1) == 0,
        "leave_safe": here in SAFE_SQUARES,
        "front": p != BASE and p == max(out),
        "back": p != BASE and p == min(out),
    }
    return {name for name, true in found.items() if true}


def study(job) -> Counter:
    player, opponent, first_seed, games = job
    agent, env, c = make_agent(player), LudoEnv(opponents=make_agent(opponent)), Counter()
    for seed in range(first_seed, first_seed + games):
        env.reset(seed=seed)
        done = False
        while not done:
            game = env.game
            enemies = enemy_tokens(game, game.current)
            options = {t: traits(game, t, enemies) for t in game.legal}
            choice = agent.choose(game)
            for habit in HABITS:
                able = sum(habit in found for found in options.values())
                if 0 < able < len(options):  # only when there was a real choice
                    c[habit, "chances"] += 1
                    c[habit, "taken"] += habit in options[choice]
                    c[habit, "by luck"] += able / len(options)
            _, _, terminated, truncated, _ = env.step(choice)
            done = terminated or truncated
    return c


def habits(pool, player: str, games: int) -> Counter:
    jobs = [(player, "heuristic", 5_000_000 + i, 25) for i in range(0, games, 25)]
    return sum(pool.map(study, jobs), Counter())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", default=str(ROOT / "training" / "best_model" / "best_model.npz"))
    parser.add_argument("--against", nargs="*", default=[], help="more opponents, each a saved .npz model")
    parser.add_argument("--games", type=int, default=2000)
    args = parser.parse_args()
    n = args.games
    with ProcessPoolExecutor() as pool:
        print(f"Win rates over {n} fresh games each")
        for opponent in ("random", "heuristic", "advanced", *args.against):
            for players in (4, 2):
                rate = win_rate(pool, args.model, opponent, players, n, seed=9_000_000)
                print(f"  {players} players vs {Path(opponent).stem:9}  {rate:6.1%} +/- {margin(rate, n):.1%}"
                      f"   (an equal player: {1 / players:.0%})")
        model, bot = habits(pool, args.model, n // 2), habits(pool, "heuristic", n // 2)
    print("\nHow often it does each thing when it has the choice")
    print(f"  {'':40}{'model':>8}{'heuristic':>11}{'by luck':>9}{'chances':>9}")
    for key, label in HABITS.items():
        chances = max(model[key, "chances"], 1)
        print(f"  {label:40}{model[key, 'taken'] / chances:8.0%}"
              f"{bot[key, 'taken'] / max(bot[key, 'chances'], 1):11.0%}"
              f"{model[key, 'by luck'] / chances:9.0%}{model[key, 'chances']:9,}")


if __name__ == "__main__":
    main()
