"""What happens at intervals during training."""

from __future__ import annotations

import csv
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from stable_baselines3.common.callbacks import BaseCallback

from .evaluate import win_rate
from .policy import NumpyPolicy

ROOT = Path(__file__).resolve().parent.parent
TRAINING = ROOT / "training"
BEST = TRAINING / "best_model"
BACKEND = ROOT / "backend" / "best_model"


def publish_best(model, policy: NumpyPolicy, info: dict, best: Path = BEST, backend: Path = BACKEND) -> None:
    """Save the best model and copy what the API needs into the backend."""
    best.mkdir(parents=True, exist_ok=True)
    backend.mkdir(parents=True, exist_ok=True)
    model.save(best / "best_model.zip")
    policy.save(best / "best_model.npz")
    (best / "info.json").write_text(json.dumps(info, indent=2))
    for name in ("best_model.npz", "info.json"):
        shutil.copy2(best / name, backend / name)


class SelfPlayCallback(BaseCallback):
    """Adds the learner to the opponent pool, evaluates it and saves the best."""

    def __init__(
        self, run: str, opponent_every: int, eval_every: int, eval_games: int = 1000,
        training: Path = TRAINING, backend: Path = BACKEND, minutes: float | None = None,
        workers: int = 4,
    ):
        super().__init__()
        self.run, self.opponent_every, self.eval_every = run, opponent_every, eval_every
        self.eval_games, self.training, self.backend = eval_games, training, backend
        self.minutes, self.workers = minutes, workers
        self.best_score = -1.0
        self.next_opponent = self.next_eval = 0

    def _on_training_start(self) -> None:
        self.started = time.time()
        self.folder = self.training / "checkpoints" / self.run
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.training / "data").mkdir(parents=True, exist_ok=True)
        self.table = self.training / "data" / f"{self.run}_eval.csv"
        self.executor = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"))
        self.next_opponent = self.num_timesteps
        self.next_eval = self.num_timesteps + self.eval_every
        # A resumed run must beat the published model, not start from nothing.
        info = self.training / "best_model" / "info.json"
        if info.exists():
            self.best_score = json.loads(info.read_text())["score"]

    def _on_rollout_start(self) -> None:
        if self.num_timesteps >= self.next_opponent:
            path = self._save("opponent")
            self.training_env.env_method("add_opponent", str(path))
            self.next_opponent = self.num_timesteps + self.opponent_every
        if self.num_timesteps >= self.next_eval:
            self._evaluate()
            self.next_eval = self.num_timesteps + self.eval_every

    def _on_step(self) -> bool:
        return self.minutes is None or time.time() - self.started < self.minutes * 60

    def _on_training_end(self) -> None:
        self._evaluate()
        self.executor.shutdown()

    def _save(self, kind: str) -> Path:
        path = self.folder / f"{kind}_{self.num_timesteps:09d}.npz"
        NumpyPolicy.from_sb3(self.model).save(path)
        return path

    def _evaluate(self) -> None:
        path = self._save("eval")
        self.model.save(self.folder / "latest.zip")
        four = win_rate(self.executor, str(path), "heuristic", 4, self.eval_games)
        two = win_rate(self.executor, str(path), "heuristic", 2, self.eval_games)
        score = (four / 0.25 + two / 0.5) / 2  # 1.0 = as good as the heuristic bot
        self.logger.record("eval/win_rate_4_players", four)
        self.logger.record("eval/win_rate_2_players", two)
        self.logger.record("eval/score", score)
        minutes = (time.time() - self.started) / 60
        new = not self.table.exists()
        with self.table.open("a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["steps", "minutes", "win_rate_4_players", "win_rate_2_players", "score"])
            writer.writerow([self.num_timesteps, f"{minutes:.1f}", four, two, f"{score:.4f}"])
        better = score > self.best_score
        print(f"{self.num_timesteps:>10,} steps  {minutes:5.1f} min  vs heuristic: "
              f"4p {four:.1%}  2p {two:.1%}{'  new best' if better else ''}", flush=True)
        if better:
            self.best_score = score
            publish_best(
                self.model, NumpyPolicy.from_sb3(self.model),
                {"run": self.run, "steps": self.num_timesteps, "score": score,
                 "win_rate_4_players": four, "win_rate_2_players": two, "eval_games": self.eval_games},
                self.training / "best_model", self.backend,
            )
