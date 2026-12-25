"""Ludo King style Ludo as a Gymnasium environment."""

import gymnasium as gym

from .agents import AdvancedHeuristicAgent, HeuristicAgent, ModelAgent, RandomAgent
from .engine import LudoGame, Move, Rules
from .env import LudoEnv
from .rewards import RewardConfig

__all__ = [
    "AdvancedHeuristicAgent", "HeuristicAgent", "LudoEnv", "LudoGame", "ModelAgent",
    "Move", "RandomAgent", "RewardConfig", "Rules",
]

if "Ludo-v0" not in gym.registry:
    gym.register("Ludo-v0", entry_point="ludo_env.env:LudoEnv")
