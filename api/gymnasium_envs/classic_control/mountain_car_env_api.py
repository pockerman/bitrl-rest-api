"""MountainCar: https://gymnasium.farama.org/environments/classic_control/mountain_car/"""
from api.core.env_router import EnvSpec, build_env_router

SPEC = EnvSpec(name="MountainCar",
               prefix="/gymnasium/mountain-car-env",
               default_version="v0",
               default_options={"max_episode_steps": 200},
               make_options=("max_episode_steps",),
               action_space={0: "Accelerate to the left",
                             1: "Don't accelerate",
                             2: "Accelerate to the right"})

mountain_car_router = build_env_router(SPEC)
