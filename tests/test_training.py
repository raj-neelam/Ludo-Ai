"""Training parts. Skipped when the training packages are not installed."""

import numpy as np
import pytest

pytest.importorskip("sb3_contrib")

from sb3_contrib import MaskablePPO  # noqa: E402

from ludo_env import LudoEnv  # noqa: E402
from rl.callbacks import publish_best  # noqa: E402
from rl.layout import TOKENS  # noqa: E402
from rl.network import TokenPolicy  # noqa: E402
from rl.policy import NumpyPolicy  # noqa: E402
from rl.selfplay import SelfPlayEnv  # noqa: E402
from rl.vec_env import BatchedVecEnv  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return MaskablePPO(TokenPolicy, LudoEnv(), seed=0, device="cpu")


@pytest.fixture(scope="module")
def mlp():
    import torch

    return MaskablePPO("MlpPolicy", LudoEnv(), seed=0, device="cpu",
                       policy_kwargs={"net_arch": [32, 32], "activation_fn": torch.nn.ReLU})


def test_token_order_does_not_matter(model):
    """Swapping two tokens must swap their chances and nothing else."""
    import torch

    env = LudoEnv()
    obs = np.stack([env.reset(seed=s)[0] for s in range(8)])
    swapped = obs.copy()
    swapped[:, TOKENS[0]], swapped[:, TOKENS[2]] = obs[:, TOKENS[2]], obs[:, TOKENS[0]]
    with torch.no_grad():
        a = model.policy.get_distribution(torch.as_tensor(obs)).distribution.probs
        b = model.policy.get_distribution(torch.as_tensor(swapped)).distribution.probs
    assert torch.allclose(a, b[:, [2, 1, 0, 3]], atol=1e-6)


@pytest.mark.parametrize("kind", ["model", "mlp"])
def test_numpy_policy_matches_pytorch(kind, request, tmp_path):
    import torch

    model = request.getfixturevalue(kind)

    NumpyPolicy.from_sb3(model).save(tmp_path / "p.npz")
    policy = NumpyPolicy.load(tmp_path / "p.npz")
    env, rng = LudoEnv(), np.random.default_rng(0)
    obs, info = env.reset(seed=0)
    for _ in range(100):
        mask = info["action_mask"]
        legal = list(np.flatnonzero(mask))
        with torch.no_grad():
            dist = model.policy.get_distribution(torch.as_tensor(obs[None]), mask[None])
        assert np.allclose(policy.probabilities(obs, legal), dist.distribution.probs[0, legal], atol=1e-5)
        obs, _, terminated, truncated, info = env.step(rng.choice(legal))
        if terminated or truncated:
            obs, info = env.reset()


def build(i):
    return lambda: SelfPlayEnv(num_players=2 if i % 4 == 3 else 4, seed=i)


def test_batched_envs_match_single_envs(model, tmp_path):
    path = str(tmp_path / "p.npz")
    NumpyPolicy.from_sb3(model).save(path)
    batched, single = BatchedVecEnv([build(i) for i in range(5)], 2), [build(i)() for i in range(5)]
    try:
        batched.env_method("add_opponent", path)
        batched.seed(0)
        obs = batched.reset()
        for i, env in enumerate(single):
            env.add_opponent(path)
            assert np.array_equal(obs[i], env.reset(seed=i)[0])
        ended = 0
        for _ in range(250):
            masks = np.stack(batched.env_method("action_masks"))
            assert np.array_equal(masks, np.stack([env.action_masks() for env in single]))
            obs, rewards, dones, infos = batched.step(masks.argmax(1))
            for i, env in enumerate(single):
                o, r, terminated, truncated, _ = env.step(masks[i].argmax())
                assert dones[i] == (terminated or truncated) and rewards[i] == pytest.approx(r)
                if dones[i]:
                    ended += 1
                    assert np.array_equal(infos[i]["terminal_observation"], o)
                    o, _ = env.reset()
                assert np.array_equal(obs[i], o)
        assert ended > 5
        assert batched.get_attr("seat", [4, 0]) == [single[4].seat, single[0].seat]
    finally:
        batched.close()


def test_opponent_pool_keeps_its_size_and_the_newest(model, tmp_path):
    path = str(tmp_path / "p.npz")
    NumpyPolicy.from_sb3(model).save(path)
    env = SelfPlayEnv(pool_size=4)
    for _ in range(9):
        env.add_opponent(path)
    newest = env.pool[-1]
    env.add_opponent(path)
    assert len(env.pool) == 4 and newest in env.pool


def test_best_model_reaches_the_backend(model, tmp_path):
    policy = NumpyPolicy.from_sb3(model)
    publish_best(model, policy, {"score": 1.0}, tmp_path / "best", tmp_path / "backend")
    assert {p.name for p in (tmp_path / "backend").iterdir()} == {"best_model.npz", "info.json"}
    copied = NumpyPolicy.load(tmp_path / "backend" / "best_model.npz")
    assert np.array_equal(copied.arrays["token_w"], policy.arrays["token_w"])
