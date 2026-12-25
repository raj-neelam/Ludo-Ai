"""Open any saved model: a value model or a PPO policy."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .policy import NumpyPolicy, PolicyAgent


def load_policy(path: str | Path):
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files}
    if "v1_w" in arrays:
        from .value import ValuePolicy  # numba loads only when needed

        return ValuePolicy(arrays)
    return NumpyPolicy(arrays)


def load_agent(path: str | Path, name: str = "AI"):
    policy = load_policy(path)
    if isinstance(policy, NumpyPolicy):
        return PolicyAgent(policy, name)
    from .value import ValueAgent

    return ValueAgent(policy, name)
