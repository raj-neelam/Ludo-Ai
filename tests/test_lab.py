"""The lab: matches, experiment totals, and the window driven by clicks."""

import time

import pygame
import pytest

from lab.app import App
from lab.experiment import Experiment, Tally, history, seats_for_game
from lab.match import names_for, simulate

SEATS = {0: "ai", 1: "heuristic", 2: "random", 3: "heuristic"}


@pytest.fixture(autouse=True)
def no_screen(monkeypatch):
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")


def test_a_person_is_called_you():
    assert names_for({0: "human", 2: "ai"}) == {0: "You", 2: "AI"}
    assert names_for({0: "human", 2: "human"}) == {0: "Player 1", 2: "Player 2"}


def test_simulation_is_repeatable_and_complete():
    a, b = simulate(SEATS, 5), simulate(SEATS, 5)
    assert a == b and a["home"][a["winner"]] == 4
    assert sum(a["captures"].values()) == sum(a["lost"].values())


def test_shuffle_keeps_the_same_players():
    seen = {tuple(seats_for_game(SEATS, s, True).values()) for s in range(200)}
    assert len(seen) == 12 and all(sorted(v) == sorted(SEATS.values()) for v in seen)
    assert seats_for_game(SEATS, 1, False) == SEATS


def test_tally_adds_up():
    tally = Tally(SEATS)
    for seed in range(40):
        tally.add(simulate(seats_for_game(SEATS, seed, True), seed))
    assert tally.games == 40
    assert sum(tally.win_rate(k) for k in tally.kinds) == pytest.approx(1)
    assert sum(sum(row.values()) for row in tally.wins.values()) == 40
    assert tally.fair_share("heuristic") == 0.5 and tally.entries["heuristic"] == 80


def test_experiment_runs_across_processes_and_is_saved(tmp_path):
    e = Experiment(SEATS, 90, workers=2, seed=1)
    deadline = time.time() + 60
    while not e.done and time.time() < deadline:
        e.poll()
        time.sleep(0.05)
    assert e.tally.games == 90
    path = tmp_path / "r.csv"
    e.save(path)
    e.save(path)
    assert [x["games"] for x in history(path)] == [90]


def test_experiment_refuses_a_human():
    with pytest.raises(ValueError):
        Experiment({0: "human", 2: "ai"}, 100)


def click(app, label_rect):
    pygame.event.post(pygame.event.Event(
        pygame.MOUSEBUTTONDOWN, button=1, pos=[v * app.window._fit()[0] for v in label_rect.center]))
    app.step()


def test_setup_controls_respond_to_clicks(tmp_path, monkeypatch):
    app = App()
    try:
        app.step()
        rects = {r.topleft: r for r, _ in app.ui.hits}
        click(app, rects[(220, 120)])  # two players
        assert app.players == 2 and list(app.chosen()) == [0, 2]
        app.seats[0] = "human"
        app.step()
        run = next(r for r, a in app.ui.hits if r.topleft == (780, 290))
        click(app, run)
        assert app.screen == "game"
    finally:
        app.window.close()
