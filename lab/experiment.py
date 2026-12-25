"""Many games on all CPU cores, added up as they arrive."""

from __future__ import annotations

import csv
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

from .match import simulate
from .players import KINDS, ROOT

RESULTS = ROOT / "lab_results" / "experiments.csv"
CHUNK = 20


def seats_for_game(seats: dict[int, str], seed: int, shuffle: bool) -> dict[int, str]:
    """With shuffle on, the same players swap colours from game to game."""
    if not shuffle:
        return seats
    kinds = list(seats.values())
    random.Random(seed ^ 0x5EED).shuffle(kinds)
    return dict(zip(seats, kinds))


def run_chunk(job: tuple[dict[int, str], int, int, bool]) -> list[dict]:
    seats, first_seed, games, shuffle = job
    return [simulate(seats_for_game(seats, s, shuffle), s) for s in range(first_seed, first_seed + games)]


class Tally:
    """Running totals of an experiment."""

    def __init__(self, seats: dict[int, str]):
        self.seats = dict(seats)
        self.kinds = list(dict.fromkeys(seats.values()))
        self.games = self.rolls = self.starter_wins = self.unfinished = 0
        self.wins = {s: dict.fromkeys(self.kinds, 0) for s in seats}  # colour, then kind
        zero = lambda: dict.fromkeys(self.kinds, 0.0)  # noqa: E731
        self.entries, self.kind_wins = zero(), zero()
        self.captures, self.lost, self.home, self.progress = zero(), zero(), zero(), zero()
        self.history: list[tuple[int, dict[str, float]]] = []  # (games, win rate per kind)

    def add(self, result: dict) -> None:
        self.games += 1
        self.rolls += result["rolls"]
        winner = result["winner"]
        if winner is None:
            self.unfinished += 1
        else:
            kind = result["seats"][winner]
            self.wins[winner][kind] += 1
            self.kind_wins[kind] += 1
            self.starter_wins += winner == result["starter"]
        for seat, kind in result["seats"].items():
            self.entries[kind] += 1
            for name in ("captures", "lost", "home", "progress"):
                getattr(self, name)[kind] += result[name][seat]

    def mark(self) -> None:
        self.history.append((self.games, {k: self.win_rate(k) for k in self.kinds}))

    def win_rate(self, kind: str) -> float:
        """Share of games won by this kind of player, all its seats together."""
        return self.kind_wins[kind] / max(self.games, 1)

    def fair_share(self, kind: str) -> float:
        """The win rate it would have if every player were equally good."""
        return list(self.seats.values()).count(kind) / len(self.seats)

    def margin(self, kind: str) -> float:
        p = self.win_rate(kind)
        return 1.96 * math.sqrt(p * (1 - p) / max(self.games, 1))

    def per_game(self, name: str, kind: str) -> float:
        """An average per player per game, for captures, lost, home, progress."""
        return getattr(self, name)[kind] / max(self.entries[kind], 1)


class Experiment:
    def __init__(self, seats: dict[int, str], games: int, shuffle: bool = True,
                 workers: int | None = None, seed: int | None = None):
        if "human" in seats.values():
            raise ValueError("an experiment cannot include a human player")
        self.tally = Tally(seats)
        self.target, self.shuffle = games, shuffle
        first = random.randrange(10**9) if seed is None else seed
        workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        self.pending = [
            self.pool.submit(run_chunk, (seats, first + i, min(CHUNK, games - i), shuffle))
            for i in range(0, games, CHUNK)
        ]
        self.started = time.time()
        self.seconds = 0.0
        self.done = self.saved = False

    def poll(self) -> None:
        """Collect finished chunks without blocking."""
        if self.done:
            return
        ready = [f for f in self.pending if f.done()]
        for future in ready:
            self.pending.remove(future)
            for result in future.result():
                self.tally.add(result)
        if ready:
            self.tally.mark()
        self.seconds = time.time() - self.started
        if not self.pending:
            self.stop()

    def stop(self) -> None:
        if self.done:
            return
        self.done = True
        self.pending.clear()
        self.pool.shutdown(wait=False, cancel_futures=True)

    def save(self, path: Path = RESULTS) -> None:
        """One row per player kind, appended to the results file, once."""
        t = self.tally
        if self.saved or not t.games:
            return
        self.saved = True
        path.parent.mkdir(parents=True, exist_ok=True)
        number = len(history(path)) + 1
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["experiment", "when", "games", "players", "shuffled", "kind", "seats",
                                 "win_rate", "captures", "tokens_lost", "tokens_home"])
            for kind in t.kinds:
                writer.writerow([
                    number, datetime.now().strftime("%Y-%m-%d %H:%M"), t.games, len(t.seats),
                    int(self.shuffle), kind, list(t.seats.values()).count(kind), f"{t.win_rate(kind):.4f}",
                    f"{t.per_game('captures', kind):.2f}", f"{t.per_game('lost', kind):.2f}",
                    f"{t.per_game('home', kind):.2f}",
                ])


def history(path: Path = RESULTS) -> list[dict]:
    """Past experiments, oldest first."""
    if not path.exists():
        return []
    found: dict[str, dict] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            entry = found.setdefault(row["experiment"], {
                "number": int(row["experiment"]), "when": row["when"],
                "games": int(row["games"]), "rates": [],
            })
            entry["rates"].append((KINDS.get(row["kind"], (row["kind"],))[0], int(row["seats"]), float(row["win_rate"])))
    return list(found.values())
