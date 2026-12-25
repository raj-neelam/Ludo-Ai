"""Ludo API. Plays the seats of the trained model.

Run from the repository root:

    uvicorn backend.main:app --port 8000
"""

# True:  local mode. Allows pages on this computer and serves the frontend at "/".
# False: cloud mode. Allows only the sites in ALLOWED_ORIGINS.
LOCAL = False

import os  # noqa: E402
from contextlib import asynccontextmanager  # noqa: E402
from pathlib import Path  # noqa: E402

from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

from . import game  # noqa: E402

# Cloud mode: the address of the web page, for example https://name.github.io
# (no path, no trailing slash). Separate several with commas.
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]

FRONTEND = Path(__file__).resolve().parent.parent / "frontend"


def create_app(local: bool = LOCAL, origins: list[str] | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        game.load_model()  # fail at start-up, not on the first move
        yield

    app = FastAPI(title="Ludo AI", lifespan=lifespan)
    cors = (
        {"allow_origin_regex": r"https?://(localhost|127\.0\.0\.1)(:\d+)?|null"}
        if local
        else {"allow_origins": ALLOWED_ORIGINS if origins is None else origins}
    )
    app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST"], allow_headers=["Content-Type"], **cors)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "mode": "local" if local else "cloud", "model": game.model_info()}

    @app.post("/api/new")
    def new(request: game.NewGame) -> game.Reply:
        return game.start(request)

    @app.post("/api/play")
    def play(request: game.Play) -> game.Reply:
        try:
            return game.play(request)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None

    if local and FRONTEND.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
    return app


app = create_app()
