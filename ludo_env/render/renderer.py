"""Animated window. The game tells it what happened, it plays that back."""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pygame

from ..constants import COLORS, HOME
from ..engine import LudoGame, Move
from . import art, layout
from .window import Window

FPS = 60
HOP_TIME = 0.17
HOP_HEIGHT = 0.38  # cells
CAPTURE_TIME = 0.55
ROLL_TIME = 0.50

Key = tuple[int, int]


class WindowClosed(Exception):
    """The user closed the window."""


class BackToMenu(WindowClosed):
    """The user pressed Esc."""


@dataclass
class Tween:
    start: layout.Spot
    end: layout.Spot
    duration: float
    delay: float = 0.0
    height: float = 0.0


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    life: float
    color: tuple[int, int, int]
    size: float
    age: float = 0.0


def smooth(t: float) -> float:
    return t * t * (3 - 2 * t)


def ease_out(t: float) -> float:
    return 1 - (1 - t) ** 3


class LudoRenderer:
    """headless=True draws to memory. frame_sink receives every frame drawn."""

    def __init__(
        self,
        headless: bool = False,
        speed: float = 1.0,
        frame_sink: Callable[[pygame.Surface], None] | None = None,
        window: Window | None = None,
        overlay: Callable[[pygame.Surface], None] | None = None,
        on_click: Callable[[tuple[float, float]], None] | None = None,
    ):
        self.headless, self.speed, self.frame_sink = headless and not window, speed, frame_sink
        self.overlay, self.on_click = overlay, on_click
        pygame.font.init()
        if self.headless:
            self.window = None
            self.screen = pygame.Surface((art.WIDTH, art.HEIGHT))
        else:
            self.window = window or Window()
            self.screen = self.window.canvas
        self.background = art.board()
        self.hint = "Space  pause     Up / Down  speed     Esc  quit"
        self.fx = random.Random(0)  # looks only, never touches the game's dice
        self.tokens = [[0] * 4 for _ in range(4)]
        self.seats: tuple[int, ...] = ()
        self.names: dict[int, str] = {}
        self._clear()

    def _clear(self) -> None:
        self.time = 0.0
        self.spots: dict[Key, layout.Spot] = {}
        self.lift: dict[Key, float] = {}
        self.particles: list[Particle] = []
        self.bars = dict.fromkeys(range(4), 0.0)
        self.active: int | None = None
        self.dice: tuple[int, int, float, float] | None = None  # value, seat, angle, scale
        self.status = ""
        self.choices: list[Key] = []
        self.banner: tuple[str, int] | None = None
        self.paused = False
        self.clicked: tuple[float, float] | None = None
        self.space = False
        self.asking: int | None = None  # seat that is being asked to roll

    # -- called by the environment ---------------------------------------

    def new_game(self, game: LudoGame, names: dict[int, str]) -> None:
        self._clear()
        self.sync(game, names)
        self._wait(0.4)

    def sync(self, game: LudoGame, names: dict[int, str]) -> None:
        """Jump straight to the current position without animation."""
        self.tokens = [list(row) for row in game.tokens]
        self.seats, self.names = game.seats, names
        self.spots = layout.arrange(self.tokens, self.seats)
        self.bars.update({s: sum(self.tokens[s]) / (4 * HOME) for s in self.seats})
        self.active = game.current
        if game.dice:
            self.dice = (game.dice, game.current, 0.0, 1.0)

    def animate_roll(self, game: LudoGame) -> None:
        seat, value = game.current, game.dice
        self.active, self.status = seat, "rolling"
        spin = self.fx.uniform(300, 420) * self.fx.choice((-1, 1))
        face, shown_for = self.fx.randint(1, 6), 0.0
        elapsed = 0.0
        while elapsed < ROLL_TIME:
            t = elapsed / ROLL_TIME
            if t > 0.7:
                face = value
            elif shown_for > 0.07:
                face, shown_for = self.fx.choice([f for f in range(1, 7) if f != face]), 0.0
            scale = min(1.0, t * 5) * (1 + 0.28 * math.sin(math.pi * t))
            self.dice = (face, seat, spin * (1 - ease_out(t)), scale)
            dt = self._frame()
            elapsed += dt
            shown_for += dt
        self.dice = (value, seat, 0.0, 1.0)
        self.status = f"rolled {value}"
        if game.sixes == 3:
            self.status = "third six, turn lost"
        elif not game.legal:
            self.status = f"rolled {value}, no move"
        self._wait(0.18 if game.legal else 0.40)

    def animate_move(self, game: LudoGame, move: Move) -> None:
        mover = (move.seat, move.token)
        row = self.tokens[move.seat]
        steps = [move.end] if move.left_base else range(move.start + 1, move.end + 1)
        for progress in steps:
            row[move.token] = progress
            last = progress == move.end
            hop = HOP_TIME * (2.0 if move.left_base else 1.0)
            victims = [(s, t) for s, t, _ in move.captured] if last else []
            for s, t in victims:
                self.tokens[s][t] = 0
            # The neighbours make room, or grow back, while the token is in the air.
            targets = layout.arrange(self.tokens, self.seats)
            tweens = {
                key: Tween(self.spots[key], spot, hop)
                for key, spot in targets.items()
                if spot != self.spots[key]
            }
            tweens[mover] = Tween(self.spots[mover], targets[mover], hop, 0.0, HOP_HEIGHT)
            for key in victims:
                tweens[key] = Tween(self.spots[key], targets[key], CAPTURE_TIME, hop * 0.55, 1.6)
            if victims:
                x, y, _ = targets[mover]
                self._burst(x, y, art.SEAT_COLORS[victims[0][0]], 26, hop * 0.8)
                self.status = f"captured {COLORS[victims[0][0]]}"
            self._run(tweens)
        if move.reached_home:
            self.status = "token home"
            x, y, _ = self.spots[mover]
            self._burst(x, y, art.SEAT_COLORS[move.seat], 30, 0.0)
            self._wait(0.35)
        self._wait(0.10)
        if game.winner == move.seat and len(game.finished) == 1:
            self._celebrate(move.seat)

    def wait_for_roll(self, game: LudoGame) -> None:
        """Wait until a person clicks their yard (or presses Space)."""
        seat = game.current
        self.active = self.asking = seat
        self.status = "click to roll"
        self.clicked, self.space = None, False
        try:
            while not self.space:
                self._frame()
                if self.clicked is None:
                    continue
                (cx, cy), self.clicked = self.clicked, None
                x, y = art.to_px(*layout.yard_center(seat))
                if max(abs(cx - x), abs(cy - y)) <= 3 * art.CELL:
                    return
        finally:
            self.asking = None

    def pick_token(self, game: LudoGame) -> int:
        """Let a person click one of the legal tokens."""
        seat = game.current
        self.choices = [(seat, t) for t in game.legal]
        self.status = "click a token"
        self.clicked = None
        try:
            while True:
                self._frame()
                if self.clicked is None:
                    continue
                cx, cy = self.clicked
                self.clicked = None
                for key in self.choices:
                    x, y, r = self.spots[key]
                    px, py = art.to_px(x, y)
                    if math.hypot(cx - px, cy - py) <= max(r * art.CELL * 1.25, 12):
                        return key[1]
        finally:
            self.choices = []

    def frame_array(self) -> np.ndarray:
        self._draw()
        return np.transpose(pygame.surfarray.array3d(self.screen), (1, 0, 2))

    def close(self) -> None:
        if self.window:
            self.window.close()

    # -- animation -------------------------------------------------------

    def _run(self, tweens: dict[Key, Tween]) -> None:
        total = max(t.delay + t.duration for t in tweens.values())
        elapsed = 0.0
        while elapsed < total:
            elapsed = min(total, elapsed + self._frame())
            for key, tw in tweens.items():
                raw = min(1.0, max(0.0, (elapsed - tw.delay) / tw.duration))
                t = smooth(raw)
                self.spots[key] = tuple(a + (b - a) * t for a, b in zip(tw.start, tw.end))
                self.lift[key] = tw.height * math.sin(math.pi * raw)
        for key, tw in tweens.items():
            self.spots[key] = tw.end
            self.lift[key] = 0.0

    def _wait(self, seconds: float) -> None:
        elapsed = 0.0
        while elapsed < seconds:
            elapsed += self._frame()

    def _burst(self, x: float, y: float, color, count: int, delay: float) -> None:
        for _ in range(count):
            angle, force = self.fx.uniform(0, 2 * math.pi), self.fx.uniform(1.0, 5.0)
            self.particles.append(Particle(
                x, y, math.cos(angle) * force, math.sin(angle) * force,
                self.fx.uniform(0.35, 0.75), art.mix(color, art.WHITE, self.fx.uniform(0, 0.5)),
                self.fx.uniform(0.05, 0.12), age=-delay,
            ))

    def _celebrate(self, seat: int) -> None:
        self.banner = (f"{COLORS[seat].upper()} WINS", seat)
        self.status = "wins the game"
        for _ in range(6):
            self._burst(self.fx.uniform(3, 12), self.fx.uniform(3, 12), art.SEAT_COLORS[seat], 40, 0)
            self._wait(0.4)

    def _frame(self) -> float:
        """Handle input, draw one frame, return the game time that passed."""
        if self.headless:
            dt = 1 / FPS
        else:
            self._events()
            while self.paused:
                self._show()
                self._events()
            dt = min(self._show(), 0.05)
        dt *= self.speed
        self.time += dt
        for p in self.particles:
            p.age += dt
            if p.age > 0:
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.vx *= 1 - 3 * dt
                p.vy *= 1 - 3 * dt
        self.particles = [p for p in self.particles if p.age < p.life]
        for seat in self.seats:
            goal = sum(self.tokens[seat]) / (4 * HOME)
            self.bars[seat] += (goal - self.bars[seat]) * min(1.0, 9 * dt)
        if self.headless:
            self._draw()
        if self.frame_sink:
            self.frame_sink(self.screen)
        return dt

    def _show(self) -> float:
        self._draw()
        if self.overlay:
            self.overlay(self.screen)
        return self.window.flip(FPS)

    def _events(self) -> None:
        for event in self.window.events():
            if event.type == pygame.QUIT:
                raise WindowClosed
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.clicked = event.pos
                if self.on_click:
                    self.on_click(event.pos)
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    raise BackToMenu
                if event.key == pygame.K_SPACE:
                    if self.asking is not None:
                        self.space = True
                    else:
                        self.paused = not self.paused
                elif event.key == pygame.K_UP:
                    self.speed = min(8.0, self.speed * 1.5)
                elif event.key == pygame.K_DOWN:
                    self.speed = max(0.25, self.speed / 1.5)

    # -- drawing ---------------------------------------------------------

    def _blit_center(self, image: pygame.Surface, x: float, y: float) -> None:
        self.screen.blit(image, (round(x - image.get_width() / 2), round(y - image.get_height() / 2)))

    def _draw(self) -> None:
        self.screen.blit(self.background, (0, 0))
        if self.active is not None:
            glow = art.yard_glow(self.active)
            glow.set_alpha(round(150 + 70 * math.sin(self.time * 5)))
            self._blit_center(glow, *art.to_px(*layout.yard_center(self.active)))
        if self.asking is None:
            self._draw_dice()
        self._draw_tokens()
        if self.asking is not None:
            self._draw_invite()
        for p in self.particles:
            if p.age > 0:
                size = p.size * (1 - p.age / p.life) * art.CELL
                if size >= 1:
                    pygame.draw.aacircle(self.screen, p.color, art.to_px(p.x, p.y), size)
        self._draw_panel()
        if self.banner:
            self._draw_banner()

    def _draw_tokens(self) -> None:
        # Lifted tokens go on top; the rest are drawn from back to front.
        order = sorted(self.spots, key=lambda k: (self.lift.get(k, 0.0) > 0, self.spots[k][1]))
        pulse = 0.5 + 0.5 * math.sin(self.time * 7)
        for key in order:
            x, y, r = self.spots[key]
            lift = self.lift.get(key, 0.0)
            px, py = art.to_px(x, y)
            diameter = round(2 * r * art.CELL)
            alpha = round(110 / (1 + lift))
            self._blit_center(art.shadow(diameter, alpha), px + 1 + lift * 5, py + 3 + lift * 7)
        for key in order:
            x, y, r = self.spots[key]
            lift = self.lift.get(key, 0.0)
            px, py = art.to_px(x, y - lift)
            diameter = round(2 * r * art.CELL * (1 + 0.12 * min(lift / HOP_HEIGHT, 1.5)))
            self._blit_center(art.token(key[0], diameter), px, py)
            if key in self.choices:
                size = diameter + 2 + 2 * round(2 * pulse)
                self._blit_center(art.ring((23, 23, 23), size + 6, 3, 255), px, py)
                self._blit_center(art.ring((255, 255, 255), size + 12, 3, 255), px, py)

    def _draw_dice(self) -> None:
        if not self.dice:
            return
        value, seat, angle, scale = self.dice
        px, py = art.to_px(*layout.yard_center(seat))
        self._blit_center(art.shadow(max(8, round(50 * scale)), 120), px + 2, py + 5)
        image = pygame.transform.rotozoom(art.die(value, seat), angle, 0.5 * max(scale, 0.05))
        self._blit_center(image, px, py)

    def _draw_invite(self) -> None:
        px, py = art.to_px(*layout.yard_center(self.asking))
        grow = 1 + 0.07 * math.sin(self.time * 6)
        self._blit_center(art.pill(round(118 * grow), round(60 * grow), 18, art.WHITE), px, py)
        self._blit_center(art.text("ROLL", "ExtraBold", 24, art.BACKGROUND), px, py)

    def _draw_panel(self) -> None:
        x, width = art.PANEL_X, art.WIDTH - art.PANEL_X - art.MARGIN
        self.screen.blit(art.text("LUDO AI", "ExtraBold", 34, art.WHITE), (x, 34))
        self.screen.blit(art.text("SELF-LEARNING AGENT", "Bold", 15, art.SEAT_COLORS[3]), (x + 1, 78))
        y = 128
        for seat in self.seats:
            color = art.SEAT_COLORS[seat]
            on = seat == self.active
            self.screen.blit(art.pill(width, 118, 16, (46, 46, 48) if on else art.CARD), (x, y))
            if on:
                self.screen.blit(art.pill(5, 78, 2, color), (x, y + 20))
            name = art.text(COLORS[seat].capitalize(), "Bold", 19, art.WHITE)
            self.screen.blit(name, (x + 22, y + 16))
            who = art.text(self.names.get(seat, ""), "Medium", 14, art.MUTED)
            self.screen.blit(who, (x + 32 + name.get_width(), y + 21))
            percent = art.text(f"{self.bars[seat]:.0%}", "Bold", 15, art.WHITE)
            self.screen.blit(percent, (x + width - 20 - percent.get_width(), y + 19))
            track = width - 42
            self.screen.blit(art.pill(track, 8, 4, (62, 62, 64)), (x + 22, y + 54))
            fill = round(track * self.bars[seat])
            if fill >= 8:
                pygame.draw.rect(self.screen, color, (x + 22, y + 54, fill, 8), border_radius=4)
            home = self.tokens[seat].count(HOME)
            line = f"{home} of 4 home"
            self.screen.blit(art.text(line, "Medium", 14, art.MUTED), (x + 22, y + 77))
            if on:
                status = art.text(self.status, "Medium", 14, art.WHITE)
                self.screen.blit(status, (x + width - 20 - status.get_width(), y + 77))
            y += 132
        self.screen.blit(art.text(self.hint, "Medium", 12, art.MUTED), (x + 1, art.HEIGHT - 54))

    def _draw_banner(self) -> None:
        label, seat = self.banner
        image = art.text(label, "ExtraBold", 40, art.WHITE)
        box = art.pill(image.get_width() + 80, 92, 24, art.BACKGROUND)
        px, py = art.to_px(7.5, 7.5)
        self._blit_center(box, px, py)
        self._blit_center(art.pill(image.get_width(), 5, 2, art.SEAT_COLORS[seat]), px, py + 30)
        self._blit_center(image, px, py - 4)
