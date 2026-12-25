"""One window that always fits the screen.

Everything is drawn on a fixed 1180 x 800 canvas, which is then scaled to the
window. Mouse positions are handed back in canvas coordinates.
"""

from __future__ import annotations

import sys

import pygame

from . import art


class Window:
    def __init__(self, title: str = "Ludo AI"):
        if sys.platform == "win32":  # otherwise Windows enlarges the window past the screen
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        pygame.display.init()
        pygame.font.init()
        pygame.display.set_caption(title)
        screen_w, screen_h = pygame.display.get_desktop_sizes()[0]
        # Leave room for the title bar and the taskbar.
        scale = min((screen_w - 40) / art.WIDTH, (screen_h - 110) / art.HEIGHT)
        scale = max(0.4, min(scale, max(1.0, screen_h / 1080)))
        self.display = pygame.display.set_mode(
            (round(art.WIDTH * scale), round(art.HEIGHT * scale)), pygame.RESIZABLE
        )
        self.canvas = pygame.Surface((art.WIDTH, art.HEIGHT))
        self.clock = pygame.time.Clock()

    def _fit(self) -> tuple[float, int, int]:
        w, h = self.display.get_size()
        scale = min(w / art.WIDTH, h / art.HEIGHT)
        return scale, round((w - art.WIDTH * scale) / 2), round((h - art.HEIGHT * scale) / 2)

    def to_canvas(self, pos) -> tuple[float, float]:
        scale, left, top = self._fit()
        return (pos[0] - left) / scale, (pos[1] - top) / scale

    def events(self) -> list[pygame.event.Event]:
        out = []
        for event in pygame.event.get():
            if event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION):
                event = pygame.event.Event(event.type, {**event.dict, "pos": self.to_canvas(event.pos)})
            out.append(event)
        return out

    def mouse(self) -> tuple[float, float]:
        return self.to_canvas(pygame.mouse.get_pos())

    def flip(self, fps: int = 60) -> float:
        """Show the canvas, wait for the next frame, return the seconds passed."""
        scale, left, top = self._fit()
        self.display = pygame.display.get_surface()
        self.display.fill(art.BACKGROUND)
        size = (round(art.WIDTH * scale), round(art.HEIGHT * scale))
        image = self.canvas if size == self.canvas.get_size() else pygame.transform.smoothscale(self.canvas, size)
        self.display.blit(image, (left, top))
        pygame.display.flip()
        return self.clock.tick(fps) / 1000

    def close(self) -> None:
        pygame.display.quit()
