"""Work out how the best model plays, in terms a person can use.

    python scripts/strategy.py --games 3000

It watches the model against the advanced heuristic bot and measures, at every real choice:
which kind of move it picks over which other kind, and what the alternatives
would have cost in win chance. It then tests a plain priority list built from
those habits, to see how much of the strength a person could copy.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ludo_env import AdvancedHeuristicAgent, LudoEnv, LudoGame  # noqa: E402
from ludo_env.constants import BASE, HOME, LAST_TRACK, SAFE_SQUARES, START, track_index  # noqa: E402
from ludo_env.outlook import after, exposure  # noqa: E402
from rl.load import load_agent, load_policy  # noqa: E402

MODEL = ROOT / "training" / "best_model" / "best_model.npz"

KINDS = {
    "finish": "Bring a token home",
    "capture": "Capture",
    "escape": "Move a threatened token out of danger",
    "leave": "Bring a new token out",
    "column": "Enter the home column",
    "safe": "Move onto a safe square",
    "risky": "Move into danger",
    "front": "Advance the leading token",
    "back": "Advance the rearmost token",
}


def kinds_of(game: LudoGame, token: int) -> set[str]:
    seat, row = game.current, game.tokens[game.current]
    p = row[token]
    tokens, victims, end = after(game, token)
    now = exposure(seat, game.tokens, game.seats, game.rules.blocks)[token]
    then = exposure(seat, tokens, game.seats, game.rules.blocks)[token]
    moving = [row[t] for t in game.legal if row[t] != BASE]
    found = {
        "finish": end == HOME,
        "capture": bool(victims),
        "escape": now > 0.1 and then < now / 2,
        "leave": p == BASE,
        "column": p <= LAST_TRACK < end < HOME,
        "safe": p != BASE and track_index(seat, end) in SAFE_SQUARES,
        "risky": then > 0.15 and then > now,
        "front": p != BASE and p == max(moving),
        "back": p != BASE and len(set(moving)) > 1 and p == min(moving),
    }
    return {name for name, true in found.items() if true}


def study(job) -> tuple[Counter, Counter]:
    path, players, first_seed, games = job
    agent, policy = load_agent(path), load_policy(path)
    env = LudoEnv(num_players=players, opponents=AdvancedHeuristicAgent())
    c, cost = Counter(), Counter()
    for seed in range(first_seed, first_seed + games):
        env.reset(seed=seed)
        done = False
        while not done:
            game = env.game
            choice = agent.choose(game)
            legal = list({game.tokens[game.current][t]: t for t in game.legal}.values())
            if choice not in legal:
                legal[[game.tokens[game.current][t] for t in legal].index(
                    game.tokens[game.current][choice])] = choice
            values = dict(zip(legal, policy.win_chances(game, legal)))
            options = {t: kinds_of(game, t) for t in legal}
            for kind in KINDS:
                with_it = [t for t in legal if kind in options[t]]
                if 0 < len(with_it) < len(legal):
                    c[kind, "chances"] += 1
                    c[kind, "taken"] += kind in options[choice]
                    c[kind, "luck"] += len(with_it) / len(legal)
                    # Win chance of the best move of this kind, minus the best without it.
                    cost[kind] += float(max(values[t] for t in with_it)
                                        - max(values[t] for t in legal if t not in with_it))
            for other in legal:
                for a in options[choice] - options[other]:
                    for b in options[other] - options[choice]:
                        c["over", a, b] += 1
            _, _, terminated, truncated, _ = env.step(choice)
            done = terminated or truncated
    return c, cost


class PriorityBot:
    """What a person could do: take the first kind of move on the list."""

    name = "Rules of thumb"

    def __init__(self, order: list[str]):
        self.order = order

    def choose(self, game: LudoGame) -> int:
        def rank(token):
            kinds = kinds_of(game, token)
            score = 0.0
            for i, kind in enumerate(self.order):
                if kind in kinds:
                    score += (-1 if kind == "risky" else 1) * 2 ** (len(self.order) - i)
            return score, game.tokens[game.current][token]

        return max(game.legal, key=rank)


def rule_games(job) -> int:
    order, players, first_seed, games = job
    env, bot, wins = LudoEnv(num_players=players, opponents=AdvancedHeuristicAgent()), PriorityBot(order), 0
    for seed in range(first_seed, first_seed + games):
        env.reset(seed=seed)
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(bot.choose(env.game))
            done = terminated or truncated
        wins += info["winner"] == info["seat"]
    return wins


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--games", type=int, default=3000)
    parser.add_argument("--json", type=Path, help="also write the numbers to this file")
    args = parser.parse_args()
    result: dict = {}
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        for players in (4, 2):
            jobs = [(args.model, players, 7_000_000 + i, 50) for i in range(0, args.games, 50)]
            c, cost = Counter(), Counter()
            for a, b in pool.map(study, jobs):
                c.update(a)
                cost.update(b)
            kinds = {
                k: {
                    "chances": c[k, "chances"],
                    "taken": c[k, "taken"] / max(c[k, "chances"], 1),
                    "luck": c[k, "luck"] / max(c[k, "chances"], 1),
                    "value": cost[k] / max(c[k, "chances"], 1),
                }
                for k in KINDS
            }
            pairs = {
                f"{a}>{b}": (c["over", a, b] / (c["over", a, b] + c["over", b, a]),
                             c["over", a, b] + c["over", b, a])
                for a in KINDS for b in KINDS
                if a < b and c["over", a, b] + c["over", b, a] >= 100
            }
            print(f"\n{players} players, {args.games} games")
            for k, v in kinds.items():
                print(f"  {KINDS[k]:38} picks it {v['taken']:4.0%} (luck {v['luck']:3.0%})"
                      f"  worth {v['value']:+.3f}  n={v['chances']:,}")
            # Order the kinds by how often each beats the others when both are on offer.
            score = {k: [] for k in KINDS}
            for name, (share, _) in pairs.items():
                a, b = name.split(">")
                score[a].append(share)
                score[b].append(1 - share)
            order = sorted(KINDS, key=lambda k: -sum(score[k]) / max(len(score[k]), 1))
            order.remove("risky")
            order.insert(min(5, len(order)), "risky")
            print("  priority:", " > ".join(order))
            jobs = [(order, players, 8_000_000 + i, 100) for i in range(0, 8000, 100)]
            rate = sum(pool.map(rule_games, jobs)) / 8000
            print(f"  priority-list player vs advanced heuristic bots: {rate:.1%}")
            result[players] = {"kinds": kinds, "pairs": pairs, "order": order, "rules_win_rate": rate}
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
