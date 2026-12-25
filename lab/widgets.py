"""Small drawing helpers and controls on the canvas."""

from __future__ import annotations

import pygame

from ludo_env.render import art

BLUE = (26, 152, 195)
LINE = (62, 62, 64)


def text(surface, content: str, x: float, y: float, size: int = 14, weight: str = "Medium",
         color=art.WHITE, anchor: str = "topleft") -> pygame.Rect:
    image = art.text(content, weight, size, color)
    box = image.get_rect(**{anchor: (round(x), round(y))})
    surface.blit(image, box)
    return box


def card(surface, rect, color=art.CARD, radius: int = 14) -> None:
    pygame.draw.rect(surface, color, rect, border_radius=radius)


class Ui:
    """Controls are redrawn every frame; each one registers what it does."""

    def __init__(self):
        self.hits: list[tuple[pygame.Rect, object]] = []
        self.mouse = (0.0, 0.0)
        self.dragging = None

    def begin(self, mouse) -> None:
        self.mouse, self.hits = mouse, []

    def button(self, surface, rect, label: str, action, selected: bool = False,
               primary: bool = False, enabled: bool = True, size: int = 14) -> None:
        rect = pygame.Rect(rect)
        hover = enabled and rect.collidepoint(self.mouse)
        if primary and enabled:
            fill, ink = (53, 173, 214) if hover else BLUE, art.BACKGROUND
        elif selected:
            fill, ink = art.WHITE, art.BACKGROUND
        else:
            fill, ink = ((58, 58, 60) if hover else (46, 46, 48)), art.WHITE if enabled else art.MUTED
        card(surface, rect, fill, 10)
        lines = label.split("\n")
        for i, line in enumerate(lines):
            y = rect.centery + (i - (len(lines) - 1) / 2) * (size + 3)
            text(surface, line, rect.centerx, y, size, "Bold", ink, "center")
        if enabled:
            self.hits.append((rect, action))

    def slider(self, surface, rect, fraction: float, on_change) -> None:
        rect = pygame.Rect(rect)
        card(surface, (rect.x, rect.centery - 4, rect.w, 8), LINE, 4)
        x = rect.x + rect.w * fraction
        card(surface, (rect.x, rect.centery - 4, max(8, x - rect.x), 8), BLUE, 4)
        pygame.draw.aacircle(surface, art.WHITE, (x, rect.centery), 12)

        def drag(pos):
            on_change(min(1.0, max(0.0, (pos[0] - rect.x) / rect.w)))

        self.hits.append((rect.inflate(24, 16), drag))

    def handle(self, event) -> None:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for rect, action in reversed(self.hits):
                if rect.collidepoint(event.pos):
                    if action.__name__ == "drag":
                        self.dragging = action
                        action(event.pos)
                    else:
                        action()
                    return
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.dragging(event.pos)
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = None
