"""The restaurant environment, see restaurant.py"""
from api.core.env_router import EnvSpec, build_env_router
from api.restaurant_env.restaurant import RestaurantEnv


def make_restaurant(env_id: str, **options) -> RestaurantEnv:
    return RestaurantEnv(**options)


SPEC = EnvSpec(name="RestaurantEnv",
               prefix="/restaurant-env",
               default_version="v1",
               default_options={"hours_left": 4,
                                "large_party_prob": 0.3,
                                "small_party_revenue": 50.0,
                                "large_party_revenue": 120.0},
               factory=make_restaurant,
               action_space={0: "Wait for a large party", 1: "Seat the small party"})

restaurant_env_router = build_env_router(SPEC)
