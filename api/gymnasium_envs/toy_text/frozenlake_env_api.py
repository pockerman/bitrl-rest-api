"""FrozenLake: https://gymnasium.farama.org/environments/toy_text/frozen_lake/"""
from api.core.env_router import EnvSpec, build_env_router

SPEC = EnvSpec(name="FrozenLake",
               prefix="/gymnasium/frozen-lake-env",
               default_version="v1",
               default_options={"map_name": "4x4", "is_slippery": True, "max_episode_steps": 500},
               make_options=("map_name", "is_slippery", "max_episode_steps"),
               has_dynamics=True)

frozenlake_router = build_env_router(SPEC)
