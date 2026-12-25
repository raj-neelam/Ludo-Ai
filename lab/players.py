"""Who can sit in a seat."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from ludo_env import AdvancedHeuristicAgent, HeuristicAgent, LudoGame, RandomAgent
from rl.load import load_agent
from rl.search import SearchAgent

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "ai": ROOT / "training" / "best_model" / "best_model.npz",
}
# key -> (label, chart colour)
KINDS = {
    "human": ("Human", (255, 255, 255)),
    "random": ("Random", (139, 139, 143)),
    "heuristic": ("Heuristic", (176, 136, 240)),
    "advanced": ("Advanced heuristic", (240, 139, 74)),
    "ai": ("AI", (64, 201, 198)),
    "search": ("Search AI", (233, 122, 176)),
}


@lru_cache(maxsize=None)
def _model(kind: str):
    return load_agent(MODELS[kind], KINDS[kind][0])


def warm_up() -> None:
    """Load the model and compile it now, so the first game does not stall."""
    game = LudoGame(4, seed=0)
    game.roll(6)
    _model("ai").choose(game)
    make_agent("search").choose(game)


def make_agent(kind: str, seed: int | None = None):
    """An agent for one seat. A person has none: the window asks them."""
    if kind == "human":
        return None
    if kind in MODELS:
        return _model(kind)
    if kind == "search":
        return SearchAgent(_model("ai").policy)
    if kind == "random":
        return RandomAgent(seed)
    return {"heuristic": HeuristicAgent, "advanced": AdvancedHeuristicAgent}[kind]()
