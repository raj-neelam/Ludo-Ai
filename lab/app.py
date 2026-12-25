"""The window: setup screen, board and experiment dashboard."""

from __future__ import annotations

import math

import pygame

from ludo_env.constants import COLORS, SEATS
from ludo_env.render import art
from ludo_env.render.renderer import BackToMenu, LudoRenderer, WindowClosed
from ludo_env.render.window import Window

from .charts import dashboard
from .experiment import Experiment, history
from .match import play_shown
from .players import KINDS, MODELS
from .widgets import BLUE, Ui, card, text

GAMES_MIN, GAMES_MAX = 100, 20_000
SPEEDS = (0.5, 1.0, 2.0, 4.0, 8.0)


class App:
    def __init__(self, window: Window | None = None):
        self.window = window or Window("Ludo AI Lab")
        self.ui = Ui()
        self.players = 4
        self.seats = ["human", "ai", "heuristic", "heuristic"]  # by colour
        self.games = 1000
        self.shuffle = True
        self.speed = 1.0
        self.screen = "setup"
        self.experiment: Experiment | None = None
        self.past = history()
        self.running = True
        self.kinds = [k for k in KINDS if k not in MODELS or MODELS[k].exists()]
        self.seats = [k if k in self.kinds else "heuristic" for k in self.seats]

    def chosen(self) -> dict[int, str]:
        return {s: self.seats[s] for s in SEATS[self.players]}

    # -- actions ----------------------------------------------------------

    def set_games(self, fraction: float) -> None:
        value = GAMES_MIN * (GAMES_MAX / GAMES_MIN) ** fraction  # finer at the low end
        step = 100 if value < 2000 else 500
        self.games = max(GAMES_MIN, min(GAMES_MAX, round(value / step) * step))

    def start_experiment(self) -> None:
        self.experiment = Experiment(self.chosen(), self.games, self.shuffle)
        self.screen = "experiment"

    def close_experiment(self) -> None:
        self.experiment.stop()
        self.experiment.save()
        self.past = history()
        self.screen = "setup"

    def start_game(self) -> None:
        self.screen = "game"

    # -- screens ----------------------------------------------------------

    def draw_setup(self, s: pygame.Surface) -> None:
        ui = self.ui
        text(s, "LUDO AI LAB", 40, 28, 27, "ExtraBold")
        text(s, "SET UP YOUR EXPERIMENT", 40, 64, 18, "Bold", BLUE)

        card(s, (32, 108, 716, 372))
        text(s, "Number of players", 52, 128, 14, "Bold")
        for i, n in enumerate((2, 3, 4)):
            ui.button(s, (220 + i * 70, 120, 62, 34), str(n),
                      lambda n=n: setattr(self, "players", n), selected=self.players == n)
        text(s, "Who sits in each seat", 52, 178, 14, "Bold")
        width = 560 / len(self.kinds)
        for row, seat in enumerate(sorted(SEATS[self.players])):
            y = 210 + row * 64
            card(s, (52, y + 9, 18, 18), art.SEAT_COLORS[seat], 9)
            text(s, COLORS[seat].capitalize(), 80, y + 9, 14, "Bold")
            for i, kind in enumerate(self.kinds):
                label = KINDS[kind][0].replace("Advanced ", "Advanced\n")
                ui.button(s, (168 + i * width, y - 2, width - 6, 40), label,
                          lambda seat=seat, kind=kind: self.seats.__setitem__(seat, kind),
                          selected=self.seats[seat] == kind, size=12)

        card(s, (760, 108, 388, 372))
        text(s, "WATCH OR PLAY", 780, 128, 14, "Bold")
        humans = list(self.chosen().values()).count("human")
        lines = (["Click ROLL in your colour, then", "click the token you want to move."] if humans
                 else ["All seats are bots.", "Sit back and watch them play."])
        for i, line in enumerate(lines):
            text(s, line, 780, 156 + i * 20, 13, color=art.MUTED)
        text(s, "Speed", 780, 214, 13, "Bold")
        for i, speed in enumerate(SPEEDS):
            ui.button(s, (780 + i * 70, 236, 62, 34), f"{speed:g}x",
                      lambda v=speed: setattr(self, "speed", v), selected=self.speed == speed, size=12)
        ui.button(s, (780, 290, 348, 48), "PLAY" if humans else "WATCH", self.start_game, primary=True)
        text(s, "In the game: Esc returns here, Up / Down", 780, 356, 12, color=art.MUTED)
        text(s, "change speed, Space rolls or pauses.", 780, 374, 12, color=art.MUTED)

        card(s, (32, 492, 716, 280))
        text(s, "RUN AN EXPERIMENT", 52, 512, 14, "Bold")
        text(s, "Many games with no board drawn, then charts.", 52, 536, 13, color=art.MUTED)
        text(s, f"{self.games:,}", 52, 562, 36, "ExtraBold")
        text(s, "games", 52, 606, 13, color=art.MUTED)
        fraction = math.log(self.games / GAMES_MIN) / math.log(GAMES_MAX / GAMES_MIN)
        ui.slider(s, (220, 578, 500, 20), fraction, self.set_games)
        text(s, f"{GAMES_MIN:,}", 220, 606, 11, color=art.MUTED)
        text(s, f"{GAMES_MAX:,}", 720, 606, 11, color=art.MUTED, anchor="topright")
        ui.button(s, (52, 644, 300, 36), ("Shuffle colours: ON" if self.shuffle else "Shuffle colours: OFF"),
                  lambda: setattr(self, "shuffle", not self.shuffle), selected=self.shuffle, size=13)
        text(s, "ON: players swap colours each game,", 372, 646, 11, color=art.MUTED)
        text(s, "so colour luck and skill are kept apart.", 372, 662, 11, color=art.MUTED)
        ui.button(s, (52, 700, 668, 48),
                  "A human cannot join an experiment: pick bots above" if humans else "RUN EXPERIMENT",
                  self.start_experiment, primary=True, enabled=not humans)

        card(s, (760, 492, 388, 280))
        total = sum(e["games"] for e in self.past)
        text(s, "EXPERIMENTS SO FAR", 780, 512, 14, "Bold")
        text(s, f"{len(self.past)} run · {total:,} games", 780, 534, 13, color=art.MUTED)
        for i, e in enumerate(reversed(self.past[-4:])):
            y = 562 + i * 50
            text(s, f"#{e['number']}  {e['games']:,} games  ·  {e['when']}", 780, y, 12, "Bold")
            parts = "   ".join(f"{name} x{seats} {rate:.0%}" for name, seats, rate in e["rates"])
            text(s, parts[:52], 780, y + 19, 12, color=art.MUTED)
        if not self.past:
            text(s, "None yet. Results are saved to", 780, 564, 12, color=art.MUTED)
            text(s, "lab_results/experiments.csv", 780, 582, 12, color=art.MUTED)

    def draw_experiment(self, s: pygame.Surface) -> None:
        e = self.experiment
        e.poll()
        if e.done:
            e.save()
        dashboard(s, e)
        if not e.done:
            self.ui.button(s, (796, 746, 170, 40), "Stop", e.stop)
        else:
            self.ui.button(s, (796, 746, 170, 40), "Run again", self.restart_experiment, primary=True)
        self.ui.button(s, (978, 746, 170, 40), "Back to setup", self.close_experiment)
        text(s, "Saved to lab_results/experiments.csv" if e.saved else "", 32, 758, 12, color=art.MUTED)

    def restart_experiment(self) -> None:
        self.experiment.save()
        self.start_experiment()

    # -- the board --------------------------------------------------------

    def run_game(self) -> None:
        """Play games on the board until the person goes back to the setup."""
        menu = pygame.Rect(1020, 738, 112, 34)
        again = pygame.Rect(884, 738, 124, 34)
        over = False
        clicked: list[str] = []

        def overlay(surface):
            ui = Ui()
            ui.begin(self.window.mouse())
            ui.button(surface, menu, "Menu", lambda: None)
            if over:
                ui.button(surface, again, "Play again", lambda: None, primary=True)

        def on_click(pos):
            if menu.collidepoint(pos):
                raise BackToMenu
            if over and again.collidepoint(pos):
                clicked.append("again")

        renderer = LudoRenderer(window=self.window, speed=self.speed, overlay=overlay, on_click=on_click)
        renderer.hint = "Esc  menu     Up / Down  speed"
        try:
            while True:
                over = False
                clicked.clear()
                play_shown(self.chosen(), renderer)
                over = True
                while not clicked:
                    renderer._frame()
        except BackToMenu:
            self.speed = min(SPEEDS, key=lambda v: abs(v - renderer.speed))
            self.screen = "setup"

    # -- main loop --------------------------------------------------------

    def step(self) -> None:
        """One frame of the setup screen or the dashboard."""
        for event in self.window.events():
            if event.type == pygame.QUIT:
                raise WindowClosed
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                if self.screen == "experiment":
                    self.close_experiment()
                else:
                    raise WindowClosed
            self.ui.handle(event)
        self.window.canvas.fill(art.BACKGROUND)
        self.ui.begin(self.window.mouse())
        if self.screen == "setup":
            self.draw_setup(self.window.canvas)
        elif self.screen == "experiment":
            self.draw_experiment(self.window.canvas)
        self.window.flip(30)

    def run(self) -> None:
        try:
            while self.running:
                if self.screen == "game":
                    self.run_game()
                else:
                    self.step()
        except WindowClosed:
            pass
        finally:
            if self.experiment:
                self.experiment.stop()
                self.experiment.save()
            self.window.close()


def main() -> None:
    App().run()
