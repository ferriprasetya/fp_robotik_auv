"""Pure deterministic current profiles used by the ROS publisher and tests."""

from __future__ import annotations

import math
import random


class CurrentProfile:
    """E1-E4 water-current profile in the world ENU frame."""

    def __init__(
        self,
        scenario: str,
        seed: int,
        knot_period_s: float = 8.0,
        constant_speed_mps: float = 0.5,
        constant_direction_deg: float = 90.0,
        min_speed_mps: float = 0.2,
        max_speed_mps: float = 0.6,
    ):
        self.scenario = scenario.upper()
        self.seed = int(seed)
        self.knot_period_s = float(knot_period_s)
        self.constant_speed_mps = float(constant_speed_mps)
        self.constant_direction_rad = math.radians(float(constant_direction_deg))
        self.min_speed_mps = float(min_speed_mps)
        self.max_speed_mps = float(max_speed_mps)
        if self.knot_period_s <= 0:
            raise ValueError("knot_period_s must be positive")
        if self.min_speed_mps < 0 or self.max_speed_mps < self.min_speed_mps:
            raise ValueError("current speed bounds are invalid")
        self._rng = random.Random(self.seed)
        self._knots: list[tuple[float, float]] = []

    def vector(self, sim_time_s: float) -> tuple[float, float, float]:
        """Return ENU current (m/s); direction is measured CCW from world +X."""
        if self.scenario == "E1":
            return (0.0, 0.0, 0.0)
        if self.scenario == "E2":
            return (
                self.constant_speed_mps * math.cos(self.constant_direction_rad),
                self.constant_speed_mps * math.sin(self.constant_direction_rad),
                0.0,
            )
        if self.scenario not in ("E3", "E4"):
            raise ValueError(f"unknown scenario {self.scenario!r}; expected E1-E4")
        if sim_time_s < 0:
            raise ValueError("sim_time_s must be non-negative")
        index = int(sim_time_s // self.knot_period_s)
        self._ensure_knots(index + 1)
        t0 = index * self.knot_period_s
        fraction = (sim_time_s - t0) / self.knot_period_s
        speed0, angle0 = self._knots[index]
        speed1, angle1 = self._knots[index + 1]
        speed = speed0 + fraction * (speed1 - speed0)
        delta = (angle1 - angle0 + math.pi) % (2 * math.pi) - math.pi
        angle = angle0 + fraction * delta
        return (speed * math.cos(angle), speed * math.sin(angle), 0.0)

    def _ensure_knots(self, last_index: int) -> None:
        while len(self._knots) <= last_index:
            self._knots.append((
                self._rng.uniform(self.min_speed_mps, self.max_speed_mps),
                self._rng.uniform(-math.pi, math.pi),
            ))


def vector_summary(vector: tuple[float, float, float]) -> tuple[float, float]:
    """Return horizontal speed and heading in degrees from world +X."""
    x, y, _ = vector
    return (math.hypot(x, y), math.degrees(math.atan2(y, x)) % 360.0)
