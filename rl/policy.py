"""A trained policy as plain numpy arrays.

Opponents in self-play and the backend only need a forward pass, one position
at a time. Numpy does that much faster than PyTorch and needs no PyTorch install.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ludo_env.engine import LudoGame
from ludo_env.observation import encode

from .layout import CONTEXT, TOKENS


def _softmax(logits: np.ndarray) -> np.ndarray:
    p = np.exp(logits - logits.max())
    return p / p.sum()


class NumpyPolicy:
    """The actor of a trained model: a plain MLP (first model) or a token net."""

    def __init__(self, arrays: dict[str, np.ndarray]):
        self.arrays = arrays
        self.token_net = "token_w" in arrays
        if not self.token_net:
            n = len(arrays) // 2
            self.layers = [(arrays[f"w{i}"], arrays[f"b{i}"]) for i in range(n)]

    @classmethod
    def from_sb3(cls, model) -> NumpyPolicy:
        import torch

        policy, arrays = model.policy, {}

        def add(w: str, b: str, layer) -> None:
            arrays[w] = layer.weight.detach().cpu().numpy().copy()
            arrays[b] = layer.bias.detach().cpu().numpy().copy()

        net = policy.mlp_extractor
        if hasattr(net, "token"):
            for name in ("token", "context", "score1", "score2", "score3"):
                add(f"{name}_w", f"{name}_b", getattr(net, name))
        else:
            linear = [m for m in net.policy_net if isinstance(m, torch.nn.Linear)]
            for i, layer in enumerate([*linear, policy.action_net]):
                add(f"w{i}", f"b{i}", layer)
        return cls(arrays)

    @classmethod
    def load(cls, path: str | Path) -> NumpyPolicy:
        with np.load(path) as data:
            return cls({name: data[name] for name in data.files})

    def save(self, path: str | Path) -> None:
        np.savez(path, **self.arrays)

    def probabilities_for(self, game: LudoGame, legal: list[int]) -> np.ndarray:
        return self.probabilities(encode(game, game.current), legal)

    def probabilities(self, obs: np.ndarray, legal: list[int]) -> np.ndarray:
        """Chance of each legal token, in the order of `legal`."""
        if not self.token_net:
            x = obs[: self.layers[0][0].shape[1]]  # older models know fewer inputs
            for w, b in self.layers[:-1]:
                x = np.maximum(w @ x + b, 0.0)
            w, b = self.layers[-1]
            return _softmax((w @ x + b)[legal])
        a = self.arrays
        tokens = np.maximum(obs[TOKENS] @ a["token_w"].T + a["token_b"], 0.0)
        context = np.maximum(a["context_w"] @ obs[CONTEXT] + a["context_b"], 0.0)
        shared = np.concatenate([tokens.mean(0), context])
        x = np.concatenate([tokens[legal], np.tile(shared, (len(legal), 1))], axis=1)
        x = np.maximum(x @ a["score1_w"].T + a["score1_b"], 0.0)
        x = np.maximum(x @ a["score2_w"].T + a["score2_b"], 0.0)
        return _softmax((x @ a["score3_w"].T + a["score3_b"])[:, 0])


class PolicyAgent:
    """Puts a NumpyPolicy in a seat. sample=True plays with some variety."""

    def __init__(self, policy: NumpyPolicy, name: str = "PPO", sample: bool = False, seed: int | None = None):
        self.policy, self.name, self.sample = policy, name, sample
        self.rng = np.random.default_rng(seed)

    def choose(self, game: LudoGame) -> int:
        p = self.policy.probabilities(encode(game, game.current), game.legal)
        if self.sample:
            i = min(int(np.searchsorted(np.cumsum(p), self.rng.random())), len(p) - 1)
        else:
            i = int(p.argmax())
        return game.legal[i]
