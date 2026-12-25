"""One game between any mix of players, with or without the board."""

from __future__ import annotations

from ludo_env.constants import HOME
from ludo_env.engine import LudoGame

from .players import KINDS, make_agent

MAX_ROLLS = 5000


def names_for(seats: dict[int, str]) -> dict[int, str]:
    humans = [s for s, kind in seats.items() if kind == "human"]
    names = {s: KINDS[kind][0] for s, kind in seats.items()}
    for i, s in enumerate(humans):
        names[s] = "You" if len(humans) == 1 else f"Player {i + 1}"
    return names


def play_shown(seats: dict[int, str], renderer, seed: int | None = None) -> int | None:
    """Animated game. `seats` maps seat number to a kind of player."""
    game = LudoGame(len(seats), seed=seed)
    agents = {s: make_agent(kind, seed) for s, kind in seats.items()}
    renderer.new_game(game, names_for(seats))
    while not game.finished and game.rolls < MAX_ROLLS:
        agent = agents[game.current]
        if agent is None:
            renderer.wait_for_roll(game)
        game.roll()
        renderer.animate_roll(game)
        if not game.legal:
            game.skip()
            continue
        # Tokens on the same square are the same choice: nothing to ask.
        if len({game.tokens[game.current][t] for t in game.legal}) == 1:
            token = game.legal[0]
        elif agent is None:
            token = renderer.pick_token(game)
        else:
            token = agent.choose(game)
        renderer.animate_move(game, game.play(token))
    return game.winner


def simulate(seats: dict[int, str], seed: int) -> dict:
    """One game without any drawing. Returns what the charts need."""
    game = LudoGame(len(seats), seed=seed)
    agents = {s: make_agent(kind, seed + s) for s, kind in seats.items()}
    starter = game.current
    captures, lost = dict.fromkeys(seats, 0), dict.fromkeys(seats, 0)
    while not game.finished and game.rolls < MAX_ROLLS:
        if not game.roll():
            game.skip()
            continue
        first = game.tokens[game.current][game.legal[0]]
        if all(game.tokens[game.current][t] == first for t in game.legal):
            token = game.legal[0]
        else:
            token = agents[game.current].choose(game)
        move = game.play(token)
        captures[move.seat] += len(move.captured)
        for victim, _, _ in move.captured:
            lost[victim] += 1
    return {
        "seats": dict(seats), "winner": game.winner, "starter": starter, "rolls": game.rolls,
        "captures": captures, "lost": lost,
        "home": {s: game.tokens[s].count(HOME) for s in seats},
        "progress": {s: sum(game.tokens[s]) / (4 * HOME) for s in seats},
    }
