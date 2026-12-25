"""The browser game must play by the same rules and make the same decisions."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

pytest.importorskip("numba")

import numpy as np  # noqa: E402

from lab.players import MODELS, make_agent  # noqa: E402
from ludo_env import AdvancedHeuristicAgent, HeuristicAgent, LudoGame  # noqa: E402
from ludo_env.observation import enemy_tokens  # noqa: E402
from rl import web  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
POSITIONS = 1500


def test_browser_model_is_the_best_model(tmp_path):
    web.export(MODELS["ai"], tmp_path / "model.js")
    assert (tmp_path / "model.js").read_text() == web.TARGET.read_text(), "run: python -m rl.web"


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_same_decisions_as_python():
    rng = random.Random(1)
    ai, search = make_agent("ai"), make_agent("search")
    advanced = AdvancedHeuristicAgent()
    positions, expected = [], []
    game = None
    while len(positions) < POSITIONS:
        if game is None or game.finished:
            game = LudoGame(rng.choice((2, 3, 4)), seed=rng.random())
        before = {"players": len(game.seats), "tokens": [list(r) for r in game.tokens],
                  "seat": game.current, "sixes": game.sixes}
        legal = list(game.roll())
        keep = rng.random() < 0.25
        want = {"legal": legal}
        if legal:
            row, seat = game.tokens[game.current], game.current
            moves = [t for i, t in enumerate(legal) if row[t] not in [row[u] for u in legal[:i]]]
            if keep:
                enemies = enemy_tokens(game, seat)
                everything = search.scores(game)
                want["scores"] = {
                    "heuristic": [HeuristicAgent._score(game, seat, t, enemies) for t in moves],
                    "advanced": [advanced._score(game, t) for t in moves],
                    "ai": ai.policy.win_chances(game, moves).tolist(),
                    "search": [everything[legal.index(t)] for t in moves],
                }
            game_dice = game.dice
            move = game.play(moves[0])
            want.update(moves=moves, captured=[list(c) for c in move.captured], end=move.end,
                        tokens=[list(r) for r in game.tokens], done=bool(game.finished))
        else:
            game_dice = game.dice
            game.skip()
        want["next"] = game.current
        if keep:
            positions.append({**before, "dice": game_dice})
            expected.append(want)

    out = subprocess.run(
        ["node", str(ROOT / "tests" / "web_check.js")], check=True, capture_output=True, text=True,
        input="\n".join(json.dumps(p) for p in positions),
    )
    for got, want in zip(json.loads(out.stdout), expected, strict=True):
        assert got["legal"] == want["legal"]
        if not want.get("done"):
            assert got["next"] == want["next"]
        if not want["legal"]:
            continue
        for name in ("captured", "end", "tokens"):
            assert got[name] == want[name]
        for kind, scores in want["scores"].items():
            assert got["bots"][kind]["moves"] == want["moves"]
            mine = [-1e9 if v is None else v for v in got["bots"][kind]["scores"]]
            scores = [1.0 if kind == "search" and v == 2.0 else v for v in scores]
            np.testing.assert_allclose(mine, scores, atol=2e-5, rtol=0, err_msg=kind)
