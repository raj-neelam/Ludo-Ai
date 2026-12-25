"""Make a value model the best one, if it beats the current best.

    python -m rl.publish training/checkpoints/td/best.npz
"""

from __future__ import annotations

import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

from rl import web
from rl.evaluate import win_rate

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = (ROOT / "training" / "best_model", ROOT / "backend" / "best_model")
GAMES = 8000


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    new = Path(sys.argv[1]).resolve()
    current = FOLDERS[0] / "best_model.npz"
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as pool:
        # Both play the same dice, so the comparison is fair.
        rates = [
            [win_rate(pool, str(path), "heuristic", players, GAMES) for players in (4, 2)]
            for path in (new, current)
        ]
    score, old = (round((four / 0.25 + two / 0.5) / 2, 4) for four, two in rates)
    four, two = rates[0]
    print(f"new {score} (4p {four:.1%}, 2p {two:.1%})   current {old}")
    if score <= old:
        print("Not better, so nothing changed.")
        return
    info = {"run": new.stem, "score": score, "win_rate_4_players": four,
            "win_rate_2_players": two, "eval_games": GAMES}
    for folder in FOLDERS:
        shutil.copy2(new, folder / "best_model.npz")
        (folder / "info.json").write_text(json.dumps(info, indent=2))
    shutil.copy2(new, ROOT / "models" / "ludo_best.npz")
    web.export()
    print("Published. Restart the lab or the backend to use it.")


if __name__ == "__main__":
    main()
