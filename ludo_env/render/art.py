"""Everything that is drawn once and reused: board, tokens, dice faces, text.

Shapes are drawn several times larger and scaled down, which gives clean edges.
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import pygame

from ..constants import SAFE_SQUARES, START_INDEX
from . import layout

CELL = 48
MARGIN = 40
BOARD = CELL * 15
WIDTH, HEIGHT = 1180, 800
PANEL_X = MARGIN + BOARD + 48

BACKGROUND = (23, 23, 23)
PLATE = (36, 36, 37)
CARD = (32, 32, 33)
CELL_COLOR = (238, 237, 233)
STAR = (176, 175, 170)
WHITE = (255, 255, 255)
MUTED = (150, 150, 152)
SEAT_COLORS = ((229, 77, 82), (62, 176, 122), (222, 172, 20), (26, 152, 195))

_FONTS = Path(__file__).parent.parent / "assets" / "fonts"
_SS = 4


def mix(a, b, t: float):
    return tuple(round(x + (y - x) * t) for x, y in zip(a, b))


def to_px(x: float, y: float) -> tuple[float, float]:
    return MARGIN + x * CELL, MARGIN + y * CELL


def _shrink(surface: pygame.Surface, factor: int = _SS) -> pygame.Surface:
    w, h = surface.get_size()
    return pygame.transform.smoothscale(surface, (w // factor, h // factor))


@lru_cache(maxsize=None)
def font(weight: str, size: int) -> pygame.font.Font:
    return pygame.font.Font(str(_FONTS / f"Montserrat-{weight}.ttf"), size)


@lru_cache(maxsize=512)
def text(content: str, weight: str, size: int, color) -> pygame.Surface:
    return font(weight, size).render(content, True, color)


def _star(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
    points = []
    for i in range(10):
        r = radius if i % 2 == 0 else radius * 0.45
        a = -math.pi / 2 + i * math.pi / 5
        points.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return points


def board() -> pygame.Surface:
    """The whole static background, including the empty side panel."""
    s = 3
    big = pygame.Surface((WIDTH * s, HEIGHT * s))
    big.fill(BACKGROUND)

    def rect(x, y, w, h, color, radius, inset=0.0, surface=big):
        px, py = to_px(x, y)
        box = pygame.Rect(
            round((px + inset) * s), round((py + inset) * s),
            round((w * CELL - 2 * inset) * s), round((h * CELL - 2 * inset) * s),
        )
        pygame.draw.rect(surface, color, box, border_radius=round(radius * s))

    def circle(x, y, r, color):
        px, py = to_px(x, y)
        pygame.draw.circle(big, color, (px * s, py * s), r * CELL * s)

    # Soft shadow under the plate, blurred at quarter size.
    small = pygame.Surface((WIDTH // 4, HEIGHT // 4))
    small.fill(BACKGROUND)
    box = pygame.Rect((MARGIN - 14) // 4, (MARGIN - 4) // 4, (BOARD + 28) // 4, (BOARD + 28) // 4)
    pygame.draw.rect(small, (8, 8, 8), box, border_radius=6)
    small = pygame.transform.gaussian_blur(small, 5)
    big.blit(pygame.transform.smoothscale(small, big.get_size()), (0, 0))
    rect(0, 0, 15, 15, PLATE, 24, inset=-12)

    for seat, (x, y) in enumerate(layout.YARD):
        color = SEAT_COLORS[seat]
        rect(x, y, 6, 6, color, 22, inset=3)
        rect(x + 0.6, y + 0.6, 4.8, 4.8, mix(color, BACKGROUND, 0.74), 18)
        for token in range(4):
            nx, ny = layout.nest(seat, token)
            circle(nx, ny, 0.56, mix(color, BACKGROUND, 0.42))
            circle(nx, ny, 0.48, mix(color, BACKGROUND, 0.60))

    starts = {START_INDEX[seat]: seat for seat in range(4)}
    for i, (c, r) in enumerate(layout.TRACK):
        seat = starts.get(i)
        rect(c, r, 1, 1, CELL_COLOR if seat is None else SEAT_COLORS[seat], 8, inset=1.5)
        if i in SAFE_SQUARES:
            px, py = to_px(c + 0.5, r + 0.5)
            color = STAR if seat is None else mix(SEAT_COLORS[seat], WHITE, 0.55)
            points = [(x * s, y * s) for x, y in _star(px, py, CELL * 0.33)]
            pygame.draw.polygon(big, color, points)
    for seat, cells in enumerate(layout.HOME_COLUMN):
        for c, r in cells:
            rect(c, r, 1, 1, SEAT_COLORS[seat], 8, inset=1.5)

    # Centre: four triangles, cut to one rounded square.
    side = round(3 * CELL * s)
    centre = pygame.Surface((side, side), pygame.SRCALPHA)
    corners = [(0, 0), (side, 0), (side, side), (0, side)]
    for seat, (a, b) in enumerate(((3, 0), (0, 1), (1, 2), (2, 3))):
        pygame.draw.polygon(centre, SEAT_COLORS[seat], [corners[a], corners[b], (side / 2, side / 2)])
    for corner in corners[:2]:
        opposite = (side - corner[0], side - corner[1])
        pygame.draw.line(centre, PLATE, corner, opposite, round(4 * s))
    mask = pygame.Surface((side, side), pygame.SRCALPHA)
    inset = round(1.5 * s)
    pygame.draw.rect(mask, WHITE, mask.get_rect().inflate(-2 * inset, -2 * inset), border_radius=8 * s)
    centre.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
    px, py = to_px(6, 6)
    big.blit(centre, (round(px * s), round(py * s)))
    return pygame.transform.smoothscale(big, (WIDTH, HEIGHT))


@lru_cache(maxsize=1024)
def token(seat: int, diameter: int) -> pygame.Surface:
    size = diameter * _SS
    pad = 2 * _SS
    big = pygame.Surface((size + 2 * pad, size + 2 * pad), pygame.SRCALPHA)
    big.fill((255, 255, 255, 0))
    c, r = (pad + size / 2, pad + size / 2), size / 2
    color = SEAT_COLORS[seat]
    pygame.draw.circle(big, WHITE, c, r)
    pygame.draw.circle(big, mix(color, (0, 0, 0), 0.22), c, r * 0.86)
    pygame.draw.circle(big, color, (c[0], c[1] - r * 0.05), r * 0.80)
    pygame.draw.circle(big, mix(color, WHITE, 0.38), (c[0], c[1] - r * 0.05), r * 0.42)
    return _shrink(big)


@lru_cache(maxsize=1024)
def shadow(diameter: int, alpha: int) -> pygame.Surface:
    pad = max(4, diameter // 4)
    size = diameter + 2 * pad
    surface = pygame.Surface((size, size), pygame.SRCALPHA)
    pygame.draw.circle(surface, (0, 0, 0, alpha), (size / 2, size / 2), diameter / 2)
    return pygame.transform.gaussian_blur(surface, max(2, pad // 2))


@lru_cache(maxsize=512)
def ring(color, diameter: int, width: int, alpha: int) -> pygame.Surface:
    size = (diameter + 4) * _SS
    big = pygame.Surface((size, size), pygame.SRCALPHA)
    big.fill((*color, 0))
    pygame.draw.circle(big, (*color, alpha), (size / 2, size / 2), diameter * _SS / 2, width * _SS)
    return _shrink(big)


@lru_cache(maxsize=None)
def yard_glow(seat: int) -> pygame.Surface:
    size = 6 * CELL * _SS
    big = pygame.Surface((size, size), pygame.SRCALPHA)
    big.fill((255, 255, 255, 0))
    pygame.draw.rect(big, WHITE, big.get_rect().inflate(-6 * _SS, -6 * _SS), 4 * _SS, 22 * _SS)
    return _shrink(big)


@lru_cache(maxsize=None)
def die(value: int, seat: int) -> pygame.Surface:
    """A dice face at twice its on-screen size, ready to be rotated."""
    side = 104
    big = pygame.Surface((side * _SS, side * _SS), pygame.SRCALPHA)
    big.fill((255, 255, 255, 0))
    pygame.draw.rect(big, WHITE, big.get_rect().inflate(-4 * _SS, -4 * _SS), border_radius=24 * _SS)
    lo, mid, hi = 0.26, 0.5, 0.74
    pips = {
        1: [(mid, mid)],
        2: [(lo, lo), (hi, hi)],
        3: [(lo, lo), (mid, mid), (hi, hi)],
        4: [(lo, lo), (hi, lo), (lo, hi), (hi, hi)],
        5: [(lo, lo), (hi, lo), (mid, mid), (lo, hi), (hi, hi)],
        6: [(lo, lo), (hi, lo), (lo, mid), (hi, mid), (lo, hi), (hi, hi)],
    }[value]
    for x, y in pips:
        pygame.draw.circle(big, mix(SEAT_COLORS[seat], (0, 0, 0), 0.25),
                           (x * side * _SS, y * side * _SS), side * _SS * 0.095)
    return _shrink(big)


@lru_cache(maxsize=256)
def pill(w: int, h: int, radius: int, color) -> pygame.Surface:
    big = pygame.Surface((w * _SS, h * _SS), pygame.SRCALPHA)
    big.fill((*color, 0))
    pygame.draw.rect(big, color, big.get_rect(), border_radius=radius * _SS)
    return _shrink(big)
