"""A restaurant with one table left for the evening. Each hour a large party arrives with
probability large_party_prob. A small party is always waiting: seat it, action 1, and earn
small_party_revenue; or wait, action 0, for a large party, which earns large_party_revenue. The
evening ends when the table is taken or the hours run out.

The observation is the number of hours left, 0 once the evening is over.
"""
from typing import Optional

import gymnasium as gym
from gymnasium import spaces

WAIT, SEAT_SMALL_PARTY = 0, 1


class RestaurantEnv(gym.Env):

    def __init__(self, *, hours_left: int = 4,
                 large_party_prob: float = 0.3,
                 small_party_revenue: float = 50.0,
                 large_party_revenue: float = 120.0):
        self.hours = hours_left
        self.hours_left = hours_left
        self.large_party_prob = large_party_prob
        self.small_party_revenue = small_party_revenue
        self.large_party_revenue = large_party_revenue
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Discrete(hours_left + 1)

    def reset(self, *, seed: Optional[int] = None,
              options: Optional[dict] = None) -> tuple[int, dict]:
        super().reset(seed=seed)
        self.hours_left = self.hours
        return self.hours_left, {}

    def step(self, action: int) -> tuple[int, float, bool, bool, dict]:
        if action == SEAT_SMALL_PARTY:
            return 0, self.small_party_revenue, True, False, {}

        self.hours_left -= 1
        if self.hours_left == 0:
            return 0, 0.0, True, False, {}

        if self.np_random.random() < self.large_party_prob:
            return 0, self.large_party_revenue, True, False, {}
        return self.hours_left, 0.0, False, False, {}
