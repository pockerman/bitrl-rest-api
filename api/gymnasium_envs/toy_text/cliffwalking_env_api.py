"""CliffWalking: https://gymnasium.farama.org/environments/toy_text/cliff_walking/"""
from api.core.env_router import EnvSpec, build_env_router

SPEC = EnvSpec(name="CliffWalking",
               prefix="/gymnasium/cliff-walking-env",
               default_version="v1",
               default_options={"max_episode_steps": 500},
               make_options=("max_episode_steps",),
               has_dynamics=True)

cliff_walking_router = build_env_router(SPEC)
