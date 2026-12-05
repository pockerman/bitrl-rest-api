"""Blackjack: https://gymnasium.farama.org/environments/toy_text/blackjack/"""
from api.core.env_router import EnvSpec, build_env_router

SPEC = EnvSpec(name="Blackjack",
               prefix="/gymnasium/black-jack-env",
               default_version="v1",
               default_options={"natural": False, "sab": False},
               make_options=("natural", "sab"),
               action_space={0: "STICK", 1: "HIT"})

black_jack_router = build_env_router(SPEC)
