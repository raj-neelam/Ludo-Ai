"""Watch a game, play one yourself, or save one as a video.

    python scripts/play.py                       four bots, animated
    python scripts/play.py --human               you against three bots (or use run.bat)
    python scripts/play.py --players 2 --speed 2
    python scripts/play.py --opponents model     bots become the trained model
    python scripts/play.py --record game.mp4     needs ffmpeg on PATH
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ludo_env import HeuristicAgent, LudoEnv, RandomAgent, Rules  # noqa: E402
from ludo_env.render import art  # noqa: E402
from ludo_env.render.renderer import FPS, LudoRenderer, WindowClosed  # noqa: E402

from rl.load import load_agent  # noqa: E402

BEST = Path(__file__).resolve().parent.parent / "training" / "best_model" / "best_model.npz"
AGENTS = {
    "random": RandomAgent,
    "heuristic": HeuristicAgent,
    "model": lambda: load_agent(BEST),
}


def play_as_human(args) -> None:
    from lab.match import play_shown
    from ludo_env.constants import SEATS

    bot = {"model": "ai"}.get(args.opponents, args.opponents)
    seats = {s: bot for s in SEATS[args.players]}
    seats[0] = "human"
    renderer = LudoRenderer(speed=args.speed)
    try:
        for i in range(args.games):
            play_shown(seats, renderer, None if args.seed is None else args.seed + i)
    except WindowClosed:
        pass
    finally:
        renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--human", action="store_true", help="play one seat with the mouse")
    parser.add_argument("--players", type=int, default=4, choices=(2, 3, 4))
    parser.add_argument("--opponents", choices=AGENTS, default="heuristic")
    parser.add_argument("--player", choices=AGENTS, default="heuristic", help="who plays the main seat")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--no-blocks", action="store_true", help="two tokens do not form a block")
    parser.add_argument("--record", metavar="FILE", help="write a video instead of opening a window")
    args = parser.parse_args()
    if args.human and args.record:
        parser.error("--human needs the window, so it cannot be combined with --record")

    if args.human:
        play_as_human(args)
        return

    ffmpeg = sink = None
    if args.record:
        ffmpeg = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{art.WIDTH}x{art.HEIGHT}", "-r", str(FPS), "-i", "-",
             "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", args.record],
            stdin=subprocess.PIPE,
        )
        import pygame

        def sink(surface):
            ffmpeg.stdin.write(pygame.image.tobytes(surface, "RGB"))

    renderer = LudoRenderer(headless=bool(args.record), speed=args.speed, frame_sink=sink)
    env = LudoEnv(
        render_mode="human", num_players=args.players, opponents=AGENTS[args.opponents](),
        rules=Rules(blocks=not args.no_blocks), renderer=renderer,
    )
    driver = AGENTS[args.player]()
    try:
        for i in range(args.games):
            env.reset(seed=None if args.seed is None else args.seed + i)
            done = False
            while not done:
                _, _, terminated, truncated, info = env.step(driver.choose(env.game))
                done = terminated or truncated
            print(f"game {i + 1}: winner seat {info['winner']} after {info['rolls']} rolls")
    except WindowClosed:
        pass
    finally:
        env.close()
        if ffmpeg:
            ffmpeg.stdin.close()
            ffmpeg.wait()


if __name__ == "__main__":
    main()
