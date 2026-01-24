import numpy as np
from typing import Optional


class RestaurantEnv:
    def __init__(self, *, hours_left: Optional[int] = 4,
                 large_party_prob: Optional[float] = 0.3,
                 small_party_revenue: Optional[float] = 50.0,
                 large_party_revenue: Optional[float] = 120.0):
        self.hours_left = hours_left
        self._hours_left_copy = hours_left
        self.large_party_prob = large_party_prob
        self.small_party_revenue = small_party_revenue
        self.large_party_revenue = large_party_revenue

    def reset(self):
        self.hours_left = self._hours_left_copy
        return self.hours_left

    def step(self, action: int):
        if action == 1:
            return 0, self.small_party_revenue, True

        self.hours_left -= 1
        if self.hours_left == 0:
            return 0, 0, True

        if np.random.rand() < self.large_party_prob:
            return 0, self.large_party_revenue, True
        else:
            return self.hours_left, 0, False

    def close(self) -> None:
        pass
