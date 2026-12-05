"""Taxi: https://gymnasium.farama.org/environments/toy_text/taxi/"""
from api.core.env_router import EnvSpec, build_env_router

SPEC = EnvSpec(name="Taxi",
               prefix="/gymnasium/taxi-env",
               default_version="v3",
               default_options={"max_episode_steps": 500},
               make_options=("max_episode_steps",),
               has_dynamics=True)

taxi_router = build_env_router(SPEC)
