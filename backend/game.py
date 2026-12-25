"""Plays games for the API.

The server keeps nothing between requests: the page sends the position and gets
the next one back. Restarts and several servers side by side cause no trouble.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

from ludo_env.constants import BASE, HOME, NUM_TOKENS, SEATS
from ludo_env.engine import LudoGame
from rl.load import load_policy

MODEL_DIR = Path(__file__).resolve().parent / "best_model"
MAX_ROLLS = 60  # per request, so watching the AI arrives in pieces

Seat = Annotated[int, Field(ge=0, le=3)]
Progress = Annotated[int, Field(ge=BASE, le=HOME)]
Row = Annotated[list[Progress], Field(min_length=NUM_TOKENS, max_length=NUM_TOKENS)]


class State(BaseModel):
    players: Literal[2, 3, 4]
    tokens: Annotated[list[Row], Field(min_length=4, max_length=4)]
    current: Seat
    dice: Annotated[int, Field(ge=0, le=6)] = 0
    sixes: Annotated[int, Field(ge=0, le=2)] = 0
    waiting: bool = False  # the dice is rolled and a person must choose
    winner: Seat | None = None


class NewGame(BaseModel):
    players: Literal[2, 3, 4] = 4
    human: Seat | None = 0  # None: the AI plays every seat


class Play(BaseModel):
    state: State
    human: Seat | None = 0
    token: Annotated[int, Field(ge=0, le=3)] | None = None


class Roll(BaseModel):
    type: Literal["roll"] = "roll"
    seat: int
    value: int
    can_move: bool
    third_six: bool


class MoveEvent(BaseModel):
    type: Literal["move"] = "move"
    seat: int
    token: int
    start: int
    end: int
    captured: list[tuple[int, int]]  # (seat, token)


class Reply(BaseModel):
    state: State
    events: list[Roll | MoveEvent]
    legal: list[int] = []
    # How strongly the model prefers each legal token, when a person must choose.
    advice: dict[int, float] = {}


@lru_cache(maxsize=1)
def load_model():
    policy = load_policy(MODEL_DIR / "best_model.npz")
    game = LudoGame(4, seed=0)
    game.roll(6)
    policy.probabilities_for(game, game.legal)  # compile now, not on the first move
    return policy


@lru_cache(maxsize=1)
def model_info() -> dict:
    return json.loads((MODEL_DIR / "info.json").read_text())


def start(request: NewGame) -> Reply:
    if request.human is not None and request.human not in SEATS[request.players]:
        request.human = SEATS[request.players][0]
    game = LudoGame(request.players)
    return _advance(game, request.players, request.human, [])


def play(request: Play) -> Reply:
    state = request.state
    game = _restore(state)
    events: list[Roll | MoveEvent] = []
    if state.waiting:
        if request.human != state.current:
            raise ValueError("it is not this player's turn")
        if request.token is None:
            raise ValueError("choose a token")
        game.legal = [t for t in range(NUM_TOKENS) if game.can_move(game.current, t, game.dice)]
        if request.token not in game.legal:
            raise ValueError("this token cannot move")
        _move(game, request.token, events)
    return _advance(game, state.players, request.human, events)


def _restore(state: State) -> LudoGame:
    game = LudoGame(state.players)
    if state.current not in game.seats:
        raise ValueError("the current player is not in this game")
    if any(p != BASE for s in range(4) if s not in game.seats for p in state.tokens[s]):
        raise ValueError("an empty seat has tokens on the board")
    if state.winner is not None or any(all(p == HOME for p in row) for row in state.tokens):
        raise ValueError("the game is over")
    if state.waiting and not state.dice:
        raise ValueError("the dice has not been rolled")
    game.tokens = [list(row) for row in state.tokens]
    game.current, game.dice, game.sixes = state.current, state.dice, state.sixes
    return game


def _advance(game: LudoGame, players: int, human: int | None, events: list) -> Reply:
    """Play until the person must choose, the game ends, or enough has happened."""
    policy = load_model()
    legal: list[int] = []
    for _ in range(MAX_ROLLS):
        if game.finished:
            break
        seat, options = game.current, game.roll()
        events.append(Roll(
            seat=seat, value=game.dice, can_move=bool(options), third_six=game.sixes == 3,
        ))
        if not options:
            game.skip()
        elif len({game.tokens[seat][t] for t in options}) == 1:
            _move(game, options[0], events)
        elif seat == human:
            legal = list(options)
            break
        else:
            _move(game, options[int(policy.probabilities_for(game, options).argmax())], events)
    advice = {}
    if legal:
        chances = policy.probabilities_for(game, legal)
        advice = {t: round(float(p), 3) for t, p in zip(legal, chances)}
    return Reply(
        state=State(
            players=players, tokens=game.tokens, current=game.current, dice=game.dice,
            sixes=game.sixes, waiting=bool(legal), winner=game.winner,
        ),
        events=events, legal=legal, advice=advice,
    )


def _move(game: LudoGame, token: int, events: list) -> None:
    move = game.play(token)
    events.append(MoveEvent(
        seat=move.seat, token=token, start=move.start, end=move.end,
        captured=[(seat, t) for seat, t, _ in move.captured],
    ))
