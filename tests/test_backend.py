"""The API: full games, bad input, and the local/cloud switch."""

import random

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from backend import main  # noqa: E402
from ludo_env.constants import HOME  # noqa: E402


@pytest.fixture(scope="module")
def client():
    with TestClient(main.create_app(local=True)) as c:
        yield c


def replay(tokens, events):
    """Apply events the way the page does."""
    for e in events:
        if e["type"] == "move":
            assert tokens[e["seat"]][e["token"]] == e["start"]
            tokens[e["seat"]][e["token"]] = e["end"]
            for seat, token in e["captured"]:
                tokens[seat][token] = 0


def test_health_names_the_model(client):
    body = client.get("/api/health").json()
    assert body["mode"] == "local" and body["model"]["score"] > 1


@pytest.mark.parametrize("players,human", [(2, 0), (3, 1), (4, 2), (4, None)])
def test_full_game(client, players, human):
    rng, tokens = random.Random(players), [[0] * 4 for _ in range(4)]
    reply = client.post("/api/new", json={"players": players, "human": human}).json()
    for _ in range(2000):
        replay(tokens, reply["events"])
        state = reply["state"]
        assert tokens == state["tokens"]
        if state["winner"] is not None:
            assert tokens[state["winner"]] == [HOME] * 4
            return
        token = None
        if state["waiting"]:
            assert state["current"] == human and len(reply["legal"]) > 1
            assert sum(reply["advice"].values()) == pytest.approx(1, abs=0.01)
            token = rng.choice(reply["legal"])
        response = client.post("/api/play", json={"state": state, "human": human, "token": token})
        assert response.status_code == 200, response.text
        reply = response.json()
    pytest.fail("the game never ended")


def state(**changes):
    base = {
        "players": 4, "tokens": [[5, 0, 0, 0], [0] * 4, [0] * 4, [0] * 4],
        "current": 0, "dice": 3, "sixes": 0, "waiting": True, "winner": None,
    }
    return base | changes


@pytest.mark.parametrize("body", [
    {"state": state(), "token": 1},  # cannot move
    {"state": state()},  # no choice made
    {"state": state(), "token": 0, "human": 1},  # someone else's turn
    {"state": state(tokens=[[99, 0, 0, 0]] + [[0] * 4] * 3), "token": 0},
    {"state": state(tokens=[[5, 0, 0, 0]] * 3), "token": 0},
    {"state": state(tokens=[[HOME] * 4] + [[0] * 4] * 3), "token": 0},
    {"state": state(players=2, current=1), "human": 1, "token": 0},
    {"state": state(players=2, tokens=[[5, 0, 0, 0], [3, 0, 0, 0], [0] * 4, [0] * 4]), "token": 0},
    {"state": state(dice=0), "token": 0},
    {"state": state(players=5), "token": 0},
])
def test_bad_requests_are_refused(client, body):
    assert client.post("/api/play", json={"human": 0} | body).status_code == 422


def allowed(app, origin):
    with TestClient(app) as c:
        return c.get("/api/health", headers={"Origin": origin}).headers.get("access-control-allow-origin")


def test_cloud_is_the_default_and_allows_only_listed_sites():
    assert main.LOCAL is False
    app = main.create_app(local=False, origins=["https://me.github.io"])
    assert allowed(app, "https://me.github.io") == "https://me.github.io"
    assert allowed(app, "https://other.example") is None
    assert allowed(app, "http://localhost:5500") is None
    with TestClient(app) as c:
        assert c.get("/").status_code == 404


def test_local_mode_allows_this_computer_and_serves_the_page(client):
    app = main.create_app(local=True)
    assert allowed(app, "http://localhost:5500") and allowed(app, "http://127.0.0.1:3000")
    assert allowed(app, "http://localhost.evil.example") is None
    assert "<title>" in client.get("/").text
