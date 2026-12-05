"""The random walk of Grokking Deep Reinforcement Learning, https://github.com/mimoralea/gym-walk"""
from api.core.env_router import EnvSpec, build_env_router
from api.gym_walk_env.gym_walk import WalkEnv


def make_walk(env_id: str, **options) -> WalkEnv:
    return WalkEnv(**options)


SPEC = EnvSpec(name="GymWalkEnv",
               prefix="/gdrl/gym-walk-env",
               default_version="v1",
               default_options={"n_states": 7, "p_stay": 0.0, "p_backward": 0.5},
               factory=make_walk,
               action_space={0: "WEST", 1: "EAST"},
               has_dynamics=True)

gym_walk_env_router = build_env_router(SPEC)
