"""Many envs per process.

SubprocVecEnv runs one env per process and waits for every process on every
step. A Ludo step is so short that the waiting costs more than the game. Here
each process steps a whole batch of envs per message.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from multiprocessing import get_context

import numpy as np
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper, VecEnv


def _worker(pipe, wrapped) -> None:
    envs = [build() for build in wrapped.var]
    try:
        while True:
            command, data = pipe.recv()
            if command == "step":
                obs, rewards, dones, masks, ends = [], [], [], [], {}
                for i, (env, action) in enumerate(zip(envs, data)):
                    o, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    if done:
                        ends[i] = {
                            "terminal_observation": o,
                            "TimeLimit.truncated": truncated and not terminated,
                            "is_success": info["winner"] == info["seat"],
                        }
                        o, _ = env.reset()
                    obs.append(o)
                    rewards.append(reward)
                    dones.append(done)
                    masks.append(env.action_masks())
                pipe.send((np.stack(obs), np.array(rewards, np.float32), np.array(dones), np.stack(masks), ends))
            elif command == "reset":
                obs = [env.reset(seed=seed)[0] for env, seed in zip(envs, data)]
                pipe.send((np.stack(obs), np.stack([env.action_masks() for env in envs])))
            elif command == "call":
                name, args, kwargs, indices = data
                pipe.send([getattr(envs[i], name)(*args, **kwargs) for i in indices])
            elif command == "get":
                pipe.send([getattr(envs[i], data[0]) for i in data[1]])
            elif command == "spaces":
                pipe.send((envs[0].observation_space, envs[0].action_space))
            else:
                return
    except (EOFError, KeyboardInterrupt):
        pass


class BatchedVecEnv(VecEnv):
    def __init__(self, builders: Sequence[Callable], workers: int):
        context = get_context("spawn")
        self.groups = [g for g in np.array_split(np.arange(len(builders)), workers) if len(g)]
        self.pipes, self.processes = [], []
        for group in self.groups:
            ours, theirs = context.Pipe()
            process = context.Process(
                target=_worker, args=(theirs, CloudpickleWrapper([builders[i] for i in group])), daemon=True
            )
            process.start()
            theirs.close()
            self.pipes.append(ours)
            self.processes.append(process)
        self.pipes[0].send(("spaces", None))
        super().__init__(len(builders), *self.pipes[0].recv())
        self.masks = np.ones((self.num_envs, self.action_space.n), dtype=bool)
        self.closed = False

    def _ask(self, command: str, per_group) -> list:
        for pipe, data in zip(self.pipes, per_group):
            pipe.send((command, data))
        return [pipe.recv() for pipe in self.pipes]

    def reset(self) -> np.ndarray:
        parts = self._ask("reset", [[self._seeds[i] for i in g] for g in self.groups])
        self._reset_seeds()
        self._reset_options()
        self.masks = np.concatenate([p[1] for p in parts])
        return np.concatenate([p[0] for p in parts])

    def step_async(self, actions: np.ndarray) -> None:
        for pipe, group in zip(self.pipes, self.groups):
            pipe.send(("step", actions[group]))

    def step_wait(self):
        obs, rewards, dones, masks, ends = zip(*(pipe.recv() for pipe in self.pipes))
        self.masks = np.concatenate(masks)
        infos: list[dict] = [{} for _ in range(self.num_envs)]
        for group, end in zip(self.groups, ends):
            for i, info in end.items():
                infos[group[i]] = info
        return np.concatenate(obs), np.concatenate(rewards), np.concatenate(dones), infos

    def env_method(self, method_name, *args, indices=None, **kwargs):
        if method_name == "action_masks" and indices is None:
            return list(self.masks)  # already here, no need to ask the workers
        return self._per_env("call", indices, lambda own: (method_name, args, kwargs, own))

    def get_attr(self, attr_name, indices=None):
        if attr_name == "action_masks":
            return [None] * len(list(self._get_indices(indices)))
        return self._per_env("get", indices, lambda own: (attr_name, own))

    def _per_env(self, command, indices, build):
        wanted = list(self._get_indices(indices))
        own = [[i for i, n in enumerate(g) if n in wanted] for g in self.groups]
        parts = self._ask(command, [build(o) for o in own])
        found = {g[i]: v for g, o, part in zip(self.groups, own, parts) for i, v in zip(o, part)}
        return [found[n] for n in wanted]

    def set_attr(self, attr_name, value, indices=None) -> None:
        raise NotImplementedError("use env_method")

    def env_is_wrapped(self, wrapper_class, indices=None) -> list[bool]:
        return [False] * len(list(self._get_indices(indices)))

    def close(self) -> None:
        if self.closed:
            return
        for pipe in self.pipes:
            try:
                pipe.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for process in self.processes:
            process.join(timeout=5)
        self.closed = True
