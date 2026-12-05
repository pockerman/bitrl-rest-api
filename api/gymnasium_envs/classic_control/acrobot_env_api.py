"""Acrobot: https://gymnasium.farama.org/environments/classic_control/acrobot/"""
from api.core.env_router import EnvSpec, build_env_router

ACTIONS_SPACE = {0: "apply -1 torque to the actuated joint",
                 1: "apply 0 torque to the actuated joint",
                 2: "apply 1 torque to the actuated joint"}

SPEC = EnvSpec(name="Acrobot",
               prefix="/gymnasium/acrobot-env",
               default_version="v1",
               default_options={"max_episode_steps": 200},
               make_options=("max_episode_steps",),
               action_space=ACTIONS_SPACE)

acrobot_router = build_env_router(SPEC)
