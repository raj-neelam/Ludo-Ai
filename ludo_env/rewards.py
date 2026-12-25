"""Reward settings, see docs. Change the numbers, not the env.

Winning is the goal and the rest are hints that speed up learning. If the hints
add up to more than a win, the agent learns to collect hints instead of winning.
"""

from __future__ import annotations

from dataclasses import dataclass

from .constants import HOME, SAFE_SQUARES, track_index
from .engine import Move


@dataclass(frozen=True)
class RewardConfig:
    win: float = 1.0
    lose: float = -1.0
    # Captures scale with how far the token had come, so sending back a token
    # that was nearly home matters far more than one that had just left base.
    capture_base: float = 0.05
    capture_progress: float = 0.15
    captured_base: float = -0.05
    captured_progress: float = -0.15
    token_home: float = 0.10
    leave_base: float = 0.03
    reach_safe: float = 0.01
    per_square: float = 0.0005
    illegal_action: float = -0.05


def move_reward(move: Move, seat: int, cfg: RewardConfig) -> float:
    """What `move`, made by anyone, is worth to `seat`."""
    if move.seat != seat:
        return sum(
            cfg.captured_base + cfg.captured_progress * progress / HOME
            for victim, _, progress in move.captured
            if victim == seat
        )
    reward = sum(cfg.capture_base + cfg.capture_progress * p / HOME for _, _, p in move.captured)
    if move.left_base:
        return reward + cfg.leave_base
    reward += cfg.per_square * (move.end - move.start)
    if move.reached_home:
        reward += cfg.token_home
    elif track_index(seat, move.end) in SAFE_SQUARES:
        reward += cfg.reach_safe
    return reward
