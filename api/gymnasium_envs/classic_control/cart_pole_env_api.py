"""CartPole: https://gymnasium.farama.org/environments/classic_control/cart_pole/"""
from api.core.env_router import EnvSpec, build_env_router

SPEC = EnvSpec(name="CartPole",
               prefix="/gymnasium/cart-pole-env",
               default_version="v1",
               action_space={0: "Push cart to the left", 1: "Push cart to the right"})

cart_pole_router = build_env_router(SPEC)
