"""LunarLander with continuous actions: https://gymnasium.farama.org/environments/box2d/lunar_lander/

The action is the throttle of the main engine and of the side engines, each in [-1, 1].
"""
from typing import Optional

from api.core.env_router import EnvSpec, build_env_router
from api.gymnasium_envs.box2d.lunar_lander_env_discrete_api import DEFAULT_OPTIONS
from api.utils.spaces.actions import ContinuousVectorAction

ACTIONS_SPACE = {0: "Main engine throttle — range [-1, 1], where 1 is full throttle",
                 1: "Side engine throttle — range [-1, 1], controlling left/right orientation."}


def check_throttles(action: list[float]) -> Optional[str]:
    if len(action) != len(ACTIONS_SPACE):
        return f"Action vector size {len(action)} != {len(ACTIONS_SPACE)}"
    return None


SPEC = EnvSpec(name="LunarLander",
               prefix="/gymnasium/lunar-lander-continuous-env",
               default_version="v3",
               default_options=DEFAULT_OPTIONS,
               fixed_options={"continuous": True},
               action_model=ContinuousVectorAction,
               action_space=ACTIONS_SPACE,
               check_action=check_throttles)

lunar_lander_continuous_router = build_env_router(SPEC)
