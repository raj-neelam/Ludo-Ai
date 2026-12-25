"""Train the value model by self-play with TD(lambda), as used for backgammon.

    python -m rl.td --minutes 90
    python -m rl.td --minutes 30 --resume training/checkpoints/td/latest.npz
"""

from __future__ import annotations

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # noqa: E402
from multiprocessing import get_context  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from rl import fast  # noqa: E402
from rl.evaluate import win_rate  # noqa: E402
from rl.value import ValuePolicy  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SIZES = (fast.FEATURES, 160, 96, 1)


def work(job):
    games, epsilon, lam, keep, seed, weights = job
    return fast.self_play(games, 0.25, epsilon, lam, keep, seed, *weights)


def export(net) -> ValuePolicy:
    arrays = {}
    for i, layer in enumerate((net[0], net[2], net[4]), 1):
        arrays[f"v{i}_w"] = layer.weight.detach().numpy().T.copy()
        arrays[f"v{i}_b"] = layer.bias.detach().numpy().copy()
    return ValuePolicy(arrays)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--minutes", type=float, default=90)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--resume", help="a .npz value model to continue from")
    parser.add_argument("--eval-minutes", type=float, default=5)
    parser.add_argument("--eval-games", type=int, default=4000)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--output", type=Path, default=ROOT / "training")
    args = parser.parse_args()

    import torch
    from torch import nn

    torch.set_num_threads(1)
    torch.manual_seed(0)
    net = nn.Sequential(
        nn.Linear(SIZES[0], SIZES[1]), nn.ReLU(), nn.Linear(SIZES[1], SIZES[2]), nn.ReLU(),
        nn.Linear(SIZES[2], 1),
    )
    if args.resume:
        with np.load(args.resume) as data, torch.no_grad():
            for i, layer in enumerate((net[0], net[2], net[4]), 1):
                layer.weight.copy_(torch.from_numpy(data[f"v{i}_w"].T.copy()))
                layer.bias.copy_(torch.from_numpy(data[f"v{i}_b"].copy()))
    optimizer = torch.optim.Adam(net.parameters(), lr=args.lr)
    loss_fn = nn.BCEWithLogitsLoss()

    folder = args.output / "checkpoints" / "td"
    folder.mkdir(parents=True, exist_ok=True)
    table = args.output / "data" / "td_eval.csv"
    table.parent.mkdir(parents=True, exist_ok=True)

    buffer_x = np.zeros((600_000, fast.FEATURES), dtype=np.float32)
    buffer_y = np.zeros(len(buffer_x), dtype=np.float32)
    filled = cursor = 0
    rng = np.random.default_rng(0)
    games = samples = steps = seed = 0
    best = -1.0
    started = time.time()
    next_eval = started + args.eval_minutes * 60
    policy = export(net)

    pool = ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"))

    def submit():
        nonlocal seed
        seed += 1
        done = min(1.0, (time.time() - started) / (args.minutes * 60))
        epsilon = 0.05 * (1 - done) + 0.005
        lam = 0.7 if done < 0.3 else 0.85
        return pool.submit(work, (100, epsilon, lam, 0.12, seed, policy.weights))

    jobs = {submit() for _ in range(args.workers + 1)}
    while True:
        finished, jobs = wait(jobs, return_when=FIRST_COMPLETED)
        for job in finished:
            x, y, played, _ = job.result()
            games += played
            samples += len(x)
            where = (cursor + np.arange(len(x))) % len(buffer_x)
            buffer_x[where], buffer_y[where] = x, y
            cursor = int((cursor + len(x)) % len(buffer_x))
            filled = min(len(buffer_x), filled + len(x))
            # Each new sample is used about four times on average.
            done = min(1.0, (time.time() - started) / (args.minutes * 60))
            for group in optimizer.param_groups:
                group["lr"] = args.lr * (0.04 + 0.96 * 0.5 * (1 + np.cos(np.pi * done)))
            for _ in range(max(1, 4 * len(x) // 1024)):
                pick = rng.integers(filled, size=1024)
                optimizer.zero_grad()
                out = net(torch.from_numpy(buffer_x[pick]))[:, 0]
                loss = loss_fn(out, torch.from_numpy(buffer_y[pick]))
                loss.backward()
                optimizer.step()
                steps += 1
            policy = export(net)

        now = time.time()
        over = now - started >= args.minutes * 60
        if now >= next_eval or over:
            next_eval = now + args.eval_minutes * 60
            path = folder / f"value_{games:08d}.npz"
            policy.save(path)
            policy.save(folder / "latest.npz")
            row = {"minutes": round((now - started) / 60, 1), "games": games}
            for opponent in ("heuristic", "advanced"):
                for players in (4, 2):
                    row[f"{opponent}_{players}p"] = win_rate(
                        pool, str(path), opponent, players, args.eval_games, seed=2_000_000)
            score = (row["advanced_4p"] / 0.25 + row["advanced_2p"] / 0.5) / 2
            row["score"] = round(score, 4)
            new = not table.exists()
            with table.open("a", newline="") as f:
                writer = csv.DictWriter(f, row.keys())
                if new:
                    writer.writeheader()
                writer.writerow(row)
            print(json.dumps(row) + f" loss={loss.item():.3f} steps={steps}"
                  + ("  new best" if score > best else ""), flush=True)
            if score > best:
                best = score
                policy.save(folder / "best.npz")
                print(f"  saved {folder / 'best.npz'}; publish with: python -m rl.publish {folder / 'best.npz'}")
        if over:
            break
        jobs |= {submit() for _ in finished}
    pool.shutdown(cancel_futures=True)


if __name__ == "__main__":
    main()
