"""The copies of an environment that the clients have made, each under its own idx."""
import asyncio
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Optional


class EnvNotFoundError(KeyError):
    """There is no environment with the idx."""


@dataclass
class ResetResult:
    observation: Any
    info: dict


@dataclass
class StepResult:
    observation: Any
    reward: Any
    terminated: Any
    truncated: Any
    info: Any


class EnvManager:
    """Makes environments with factory, keeps each under a new idx, and steps, resets and closes
    them. An environment follows the Gymnasium API: reset() returns (observation, info) and step()
    (observation, reward, terminated, truncated, info).

    The calls on one environment are serialised by a lock of its own.
    """

    def __init__(self, factory: Callable[..., Any]):
        self._factory = factory
        self._envs: dict[str, Any] = {}
        self._locks: dict[str, asyncio.Lock] = {}

    def __len__(self) -> int:
        return len(self._envs)

    def __contains__(self, idx: str) -> bool:
        return idx in self._envs

    def is_alive(self, idx: str) -> bool:
        return idx in self._envs

    def get(self, idx: str) -> Any:
        """The environment with the idx. Raises EnvNotFoundError if there is none."""
        try:
            return self._envs[idx]
        except KeyError:
            raise EnvNotFoundError(idx) from None

    async def make(self, *args, **kwargs) -> str:
        """Make an environment with factory(*args, **kwargs) and return its new idx."""
        env = self._factory(*args, **kwargs)
        idx = uuid.uuid4().hex
        self._envs[idx] = env
        self._locks[idx] = asyncio.Lock()
        return idx

    async def reset(self, idx: str, seed: Optional[int] = None,
                    options: Optional[dict] = None) -> ResetResult:
        env = self.get(idx)
        async with self._locks[idx]:
            observation, info = env.reset(seed=seed, options=options)
        return ResetResult(observation=observation, info=info)

    async def step(self, idx: str, action: Any) -> StepResult:
        env = self.get(idx)
        async with self._locks[idx]:
            observation, reward, terminated, truncated, info = env.step(action)
        return StepResult(observation=observation, reward=reward, terminated=terminated,
                          truncated=truncated, info=info)

    async def close(self, idx: str) -> bool:
        """Close and forget the environment. Returns False if there is none with the idx."""
        if idx not in self._envs:
            return False
        async with self._locks[idx]:
            env = self._envs.pop(idx)
            env.close()
        del self._locks[idx]
        return True
