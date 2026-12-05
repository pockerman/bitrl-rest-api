"""LunarLander with discrete actions: https://gymnasium.farama.org/environments/box2d/lunar_lander/"""
from api.core.env_router import EnvSpec, build_env_router

DEFAULT_OPTIONS = {"gravity": -10.0, "enable_wind": False, "wind_power": 15.0,
                   "turbulence_power": 1.5}

SPEC = EnvSpec(name="LunarLander",
               prefix="/gymnasium/lunar-lander-discrete-env",
               default_version="v3",
               default_options=DEFAULT_OPTIONS,
               fixed_options={"continuous": False},
               action_space={0: "do nothing",
                             1: "fire left orientation engine",
                             2: "fire main engine",
                             3: "fire right orientation engine"})

lunar_lander_discrete_router = build_env_router(SPEC)
