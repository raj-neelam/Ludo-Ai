"""Train by self-play with MaskablePPO.

    python scripts/train.py --steps 5000000
    python scripts/train.py --minutes 30
    python scripts/train.py --resume training/checkpoints/my_run/latest.zip --run my_run_2
    tensorboard --logdir training/logs
"""

from __future__ import annotations

import os

# One math thread per env process, otherwise they fight over the cores.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl.selfplay import SelfPlayEnv  # noqa: E402


def make_env(index: int, seed: int):
    """Every fourth env is a two-player game, so one model learns both."""
    def build():
        return SelfPlayEnv(num_players=2 if index % 4 == 3 else 4, seed=seed + index)
    return build


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--steps", type=int, default=5_000_000)
    parser.add_argument("--minutes", type=float, help="stop after this long, whatever --steps says")
    parser.add_argument("--envs", type=int, default=128, help="games in parallel, split over the CPU cores")
    parser.add_argument("--run", default=time.strftime("ppo_%Y%m%d_%H%M"))
    parser.add_argument("--resume", help="a .zip checkpoint to continue from")
    parser.add_argument("--device", default="cpu", help="cpu is usually fastest for a network this small")
    parser.add_argument("--opponent-every", type=int, default=100_000)
    parser.add_argument("--eval-every", type=int, default=250_000)
    parser.add_argument("--eval-games", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "training")
    parser.add_argument("--backend", type=Path, default=ROOT / "backend" / "best_model")
    args = parser.parse_args()

    import torch
    from sb3_contrib import MaskablePPO
    from stable_baselines3.common.vec_env import VecMonitor

    from rl.callbacks import SelfPlayCallback
    from rl.network import TokenPolicy
    from rl.vec_env import BatchedVecEnv

    cores = os.cpu_count() or 4
    torch.set_num_threads(cores)
    env = VecMonitor(BatchedVecEnv([make_env(i, args.seed) for i in range(args.envs)], cores),
                     info_keywords=("is_success",))
    log_dir = str(args.output / "logs")
    if args.resume:
        model = MaskablePPO.load(args.resume, env=env, device=args.device, tensorboard_log=log_dir)
    else:
        model = MaskablePPO(
            TokenPolicy, env, device=args.device, seed=args.seed, tensorboard_log=log_dir,
            learning_rate=lambda left: 5e-4 * max(left, 0.05),
            n_steps=max(32, 32768 // args.envs), batch_size=4096, n_epochs=4,
            gamma=0.999, gae_lambda=0.95, ent_coef=0.005, clip_range=0.2,
        )
    callback = SelfPlayCallback(
        args.run, args.opponent_every, args.eval_every, args.eval_games,
        training=args.output, backend=args.backend, minutes=args.minutes, workers=cores,
    )
    try:
        model.learn(args.steps, callback=callback, tb_log_name=args.run,
                    reset_num_timesteps=not args.resume)
    finally:
        env.close()


if __name__ == "__main__":
    main()
