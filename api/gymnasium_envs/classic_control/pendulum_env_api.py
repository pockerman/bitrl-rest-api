"""Pendulum: https://gymnasium.farama.org/environments/classic_control/pendulum/

The action is the torque applied to the free end of the pendulum, in [-2, 2].
"""
from typing import Optional

from api.core.env_router import EnvSpec, build_env_router
from api.utils.spaces.actions import ContinuousAction

MAX_TORQUE = 2.0


def check_torque(torque: float) -> Optional[str]:
    if not -MAX_TORQUE <= torque <= MAX_TORQUE:
        return f"Action {torque} not in [{-MAX_TORQUE}, {MAX_TORQUE}] range"
    return None


SPEC = EnvSpec(name="Pendulum",
               prefix="/gymnasium/pendulum-env",
               default_version="v1",
               default_options={"g": 10.0, "max_episode_steps": 200},
               make_options=("g", "max_episode_steps"),
               action_model=ContinuousAction,
               action_space=[1],
               check_action=check_torque,
               to_env_action=lambda torque: [torque])

pendulum_router = build_env_router(SPEC)
