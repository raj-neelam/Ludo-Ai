"""The Gymnasium environment."""

from __future__ import annotations

from collections.abc import Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .agents import Agent, RandomAgent
from .constants import NUM_TOKENS
from .engine import LudoGame, Rules
from .observation import OBS_SIZE, encode
from .rewards import RewardConfig, move_reward


class LudoEnv(gym.Env):
    """One learning agent against 1 to 3 opponents that live inside the env.

    One step is one *decision* by the learning agent. The env then rolls and
    plays for everybody else until the agent has to decide again. Turns with no
    legal move are always skipped. Turns with only one real choice are played
    automatically unless auto_forced is False.

    Self-play: pass opponents that wrap the current or an older model, or swap
    them between episodes with set_opponents().
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        render_mode: str | None = None,
        num_players: int = 4,
        opponents: Agent | Sequence[Agent] | None = None,
        rules: Rules | None = None,
        rewards: RewardConfig | None = None,
        auto_forced: bool = True,
        max_rolls: int = 5000,
        speed: float = 1.0,
        renderer=None,
    ):
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unknown render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.game = LudoGame(num_players, rules)
        self.rewards = rewards or RewardConfig()
        self.auto_forced = auto_forced
        self.max_rolls = max_rolls
        self.speed = speed
        self.set_opponents(opponents or RandomAgent())

        self.action_space = spaces.Discrete(NUM_TOKENS)
        self.observation_space = spaces.Box(-1.0, 1.0, (OBS_SIZE,), np.float32)
        self.seat = self.game.seats[0]
        self.players: dict[int, Agent | None] = {}
        self._renderer = renderer  # normally created on first use

    def set_opponents(self, opponents: Agent | Sequence[Agent]) -> None:
        """One agent for every other seat, or one per seat in turn order."""
        if isinstance(opponents, Sequence):
            if len(opponents) != len(self.game.seats) - 1:
                raise ValueError(f"need {len(self.game.seats) - 1} opponents")
            self.opponents = list(opponents)
        else:
            self.opponents = [opponents] * (len(self.game.seats) - 1)

    # -- Gymnasium API ---------------------------------------------------

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        """options={"seat": n} fixes the agent's seat, otherwise it is random."""
        super().reset(seed=seed)
        for agent in self.opponents:
            if isinstance(agent, RandomAgent):
                agent.rng.seed(int(self.np_random.integers(2**62)))
        seats = self.game.seats
        wanted = (options or {}).get("seat")
        if wanted is not None and wanted not in seats:
            raise ValueError(f"seat must be one of {seats}")
        self.seat = int(self.np_random.choice(seats)) if wanted is None else wanted
        i = seats.index(self.seat)
        order = seats[i + 1:] + seats[:i]
        self.players = {self.seat: None, **dict(zip(order, self.opponents))}

        # Repeat in the rare case that a game ends before the agent ever had a
        # choice, so that every episode starts with a real decision.
        while True:
            self.game.reset(int(self.np_random.integers(2**62)))
            if self.render_mode == "human":
                self._get_renderer().new_game(self.game, self._names())
            self._advance()
            if self.game.legal:
                break
        return self._obs(), self._info()

    def step(self, action):
        game = self.game
        if not game.legal or game.finished:
            raise gym.error.ResetNeeded("call reset() before step()")
        token, reward = int(action), 0.0
        illegal = token not in game.legal
        if illegal:  # punish it, then keep the game going with a legal move
            reward += self.rewards.illegal_action
            token = int(self.np_random.choice(game.legal))
        reward += self._play(token)
        reward += self._advance()

        terminated = game.winner is not None
        truncated = not terminated and game.rolls >= self.max_rolls
        if terminated:
            reward += self.rewards.win if game.winner == self.seat else self.rewards.lose
        info = self._info()
        info["illegal_action"] = illegal
        return self._obs(), float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        """Legal tokens as booleans. MaskablePPO looks for this name."""
        mask = np.zeros(NUM_TOKENS, dtype=bool)
        mask[self.game.legal] = True
        return mask

    def render(self):
        if self.render_mode == "rgb_array":
            renderer = self._get_renderer()
            renderer.sync(self.game, self._names())
            return renderer.frame_array()
        return None  # human mode draws itself while the game runs

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    # -- game loop -------------------------------------------------------

    def _advance(self) -> float:
        """Play on until the agent must decide or the game ends."""
        game, reward = self.game, 0.0
        human = self.render_mode == "human"
        while not game.finished and game.rolls < self.max_rolls:
            game.roll()
            if human:
                self._renderer.animate_roll(game)
            if not game.legal:
                game.skip()
                continue
            agent = self.players[game.current]
            # Tokens standing on the same square are the same choice.
            one_choice = len({game.tokens[game.current][t] for t in game.legal}) == 1
            if one_choice and (agent is not None or self.auto_forced):
                reward += self._play(game.legal[0])
            elif agent is None:
                break
            else:
                reward += self._play(agent.choose(game))
        return reward

    def _play(self, token: int) -> float:
        move = self.game.play(token)
        if self.render_mode == "human":
            self._renderer.animate_move(self.game, move)
        return move_reward(move, self.seat, self.rewards)

    # -- helpers ---------------------------------------------------------

    def _obs(self) -> np.ndarray:
        return encode(self.game, self.seat)

    def _info(self) -> dict:
        return {
            "action_mask": self.action_masks(),
            "seat": self.seat,
            "dice": self.game.dice,
            "winner": self.game.winner,
            "rolls": self.game.rolls,
        }

    def _names(self) -> dict[int, str]:
        return {s: "Agent" if a is None else a.name for s, a in self.players.items()}

    def _get_renderer(self):
        if self._renderer is None:
            from .render.renderer import LudoRenderer  # pygame loads only when drawing

            self._renderer = LudoRenderer(headless=self.render_mode != "human", speed=self.speed)
        return self._renderer
