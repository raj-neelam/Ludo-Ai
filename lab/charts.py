"""The experiment dashboard."""

from __future__ import annotations

import pygame

from ludo_env.constants import COLORS
from ludo_env.render import art

from .experiment import Experiment
from .players import KINDS
from .widgets import BLUE, LINE, card, text


def short(kind: str) -> str:
    return KINDS[kind][0].replace("Advanced", "Adv.")


def tile(surface, rect, label: str, value: str, note: str = "") -> None:
    card(surface, rect)
    text(surface, label, rect[0] + 16, rect[1] + 12, 12, "Bold", art.MUTED)
    text(surface, value, rect[0] + 16, rect[1] + 30, 26, "ExtraBold")
    if note:
        text(surface, note, rect[0] + 16, rect[1] + 64, 11, color=art.MUTED)


def legend(surface, kinds, x: float, y: float) -> None:
    for kind in kinds:
        label, color = KINDS[kind]
        card(surface, (x, y + 2, 10, 10), color, 3)
        x = text(surface, label, x + 16, y, 12).right + 16


def wins_by_colour(surface, rect, t) -> None:
    """One bar per colour, split by the kind of player who won with it."""
    x, y, w, h = rect
    card(surface, rect)
    text(surface, "WINS BY COLOUR", x + 16, y + 12, 13, "Bold")
    legend(surface, t.kinds, x + 16, y + 36)
    totals = {s: sum(t.wins[s].values()) for s in t.seats}
    top = max(max(totals.values()), 1)
    base, height = y + h - 30, h - 112
    slot = (w - 32) / len(t.seats)
    for i, seat in enumerate(sorted(t.seats)):
        left = x + 16 + i * slot + slot * 0.22
        width = slot * 0.56
        level = base
        for kind in t.kinds:
            part = height * t.wins[seat][kind] / top
            if part >= 1:
                pygame.draw.rect(surface, KINDS[kind][1], (left, level - part, width, part))
                level -= part
        share = totals[seat] / max(t.games, 1)
        text(surface, f"{totals[seat]:,}  ({share:.0%})", left + width / 2, level - 4, 12, "Bold",
             anchor="midbottom")
        card(surface, (left, base + 4, width, 5), art.SEAT_COLORS[seat], 2)
        text(surface, COLORS[seat].capitalize(), left + width / 2, base + 13, 12, anchor="midtop")


def rate_by_kind(surface, rect, t) -> None:
    x, y, w, h = rect
    card(surface, rect)
    text(surface, "WIN RATE BY PLAYER", x + 16, y + 12, 13, "Bold")
    text(surface, "white mark: equal-strength share", x + 16, y + 34, 11, color=art.MUTED)
    row = min(52, (h - 66) / len(t.kinds))
    track_x, track_w = x + 110, w - 126
    for i, kind in enumerate(t.kinds):
        label, color = short(kind), KINDS[kind][1]
        top = y + 62 + i * row
        seats = list(t.seats.values()).count(kind)
        text(surface, f"{label} x{seats}", x + 16, top + 2, 13, "Bold")
        card(surface, (track_x, top + 4, track_w, 14), LINE, 4)
        card(surface, (track_x, top + 4, max(2, track_w * t.win_rate(kind)), 14), color, 4)
        mark = track_x + track_w * t.fair_share(kind)
        pygame.draw.rect(surface, art.WHITE, (mark - 1, top, 3, 22))
        text(surface, f"{t.win_rate(kind):.1%} ±{t.margin(kind):.1%}", track_x, top + 23, 11,
             color=art.MUTED)


def rate_over_time(surface, rect, t, target: int) -> None:
    x, y, w, h = rect
    card(surface, rect)
    text(surface, "WIN RATE AS GAMES ADD UP", x + 16, y + 12, 13, "Bold")
    left, top, width, height = x + 46, y + 42, w - 62, h - 72
    highest = max([t.fair_share(k) for k in t.kinds] + [t.win_rate(k) for k in t.kinds])
    ceiling = min(1.0, max(0.2, round(highest * 1.35, 1)))
    for i in range(5):
        level = top + height - height * i / 4
        pygame.draw.line(surface, LINE, (left, level), (left + width, level))
        text(surface, f"{ceiling * i / 4:.0%}", left - 8, level, 11, color=art.MUTED, anchor="midright")
    for kind in t.kinds:
        points = [
            (left + width * games / target, top + height - height * min(rates[kind], ceiling) / ceiling)
            for games, rates in t.history
        ]
        if len(points) > 1:
            pygame.draw.lines(surface, KINDS[kind][1], False, points, 3)
    text(surface, "0", left, top + height + 8, 11, color=art.MUTED)
    text(surface, f"{target:,} games", left + width, top + height + 8, 11, color=art.MUTED,
         anchor="topright")


def table(surface, rect, t) -> None:
    x, y, w, h = rect
    card(surface, rect)
    text(surface, "PER PLAYER, PER GAME", x + 16, y + 12, 13, "Bold")
    columns = (("Captures", "captures"), ("Lost", "lost"), ("Home", "home"), ("Progress", "progress"))
    xs = [x + 152, x + 225, x + 290, x + w - 16]
    for (label, _), cx in zip(columns, xs):
        text(surface, label, cx, y + 40, 11, "Bold", art.MUTED, "topright")
    row = min(30, (h - 66) / len(t.kinds))
    for i, kind in enumerate(t.kinds):
        top = y + 62 + i * row
        card(surface, (x + 16, top + 3, 10, 10), KINDS[kind][1], 3)
        text(surface, short(kind), x + 32, top, 13, "Bold")
        for (_, name), cx in zip(columns, xs):
            value = t.per_game(name, kind)
            shown = f"{value:.0%}" if name == "progress" else f"{value:.2f}"
            text(surface, shown, cx, top, 13, anchor="topright")


def dashboard(surface, experiment: Experiment) -> None:
    t = experiment.tally
    state = "FINISHED" if t.games >= experiment.target else "STOPPED" if experiment.done else "RUNNING"
    text(surface, "EXPERIMENT", 32, 22, 27, "ExtraBold")
    text(surface, f"{len(t.seats)} PLAYERS · {state}"
         + (" · COLOURS SHUFFLED" if experiment.shuffle else ""), 32, 58, 14, "Bold", BLUE)
    card(surface, (32, 88, 1116, 10), LINE, 5)
    card(surface, (32, 88, max(10, 1116 * t.games / experiment.target), 10), BLUE, 5)
    seconds = max(experiment.seconds, 1e-6)
    tile(surface, (32, 110, 270, 88), "GAMES PLAYED", f"{t.games:,}", f"of {experiment.target:,}")
    tile(surface, (314, 110, 270, 88), "SPEED", f"{t.games / seconds:,.0f}/s",
         f"{experiment.seconds:.0f} seconds so far")
    tile(surface, (596, 110, 270, 88), "DICE ROLLS PER GAME", f"{t.rolls / max(t.games, 1):,.0f}",
         f"{t.unfinished} games unfinished" if t.unfinished else "average")
    tile(surface, (878, 110, 270, 88), "STARTER WINS", f"{t.starter_wins / max(t.games, 1):.1%}",
         f"{1 / len(t.seats):.0%} means no first-move edge")
    wins_by_colour(surface, (32, 210, 620, 290), t)
    rate_by_kind(surface, (664, 210, 484, 290), t)
    rate_over_time(surface, (32, 512, 620, 222), t, experiment.target)
    table(surface, (664, 512, 484, 222), t)
