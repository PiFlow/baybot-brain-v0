"""Simple simulated robot body for Baybot Brain v0/v0.1."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass
class Robot:
    """A tiny differential-drive-inspired robot.

    v0 uses four discrete actions because they are easy to understand and work
    well with a minimal reinforcement-learning loop. v0.1 adds continuous
    left/right wheel speeds for action-conditioned world-model experiments.
    """

    x: float
    y: float
    heading: float
    radius: float = 15.0
    forward_speed: float = 5.0
    turn_angle: float = 0.15
    wheel_base: float = 36.0
    max_wheel_speed: float = 6.0

    def move_forward(self) -> None:
        """Move in the direction the robot is facing."""

        self.x += math.cos(self.heading) * self.forward_speed
        self.y += math.sin(self.heading) * self.forward_speed

    def turn_left(self) -> None:
        """Rotate counter-clockwise."""

        self.heading = self._wrap_angle(self.heading - self.turn_angle)

    def turn_right(self) -> None:
        """Rotate clockwise."""

        self.heading = self._wrap_angle(self.heading + self.turn_angle)

    def stop(self) -> None:
        """No-op action for v0."""

    def apply_wheel_speeds(self, left_speed: float, right_speed: float) -> None:
        """Apply continuous differential-drive wheel speeds in [-1, 1]."""

        left = max(-1.0, min(1.0, float(left_speed))) * self.max_wheel_speed
        right = max(-1.0, min(1.0, float(right_speed))) * self.max_wheel_speed

        linear_velocity = 0.5 * (left + right)
        angular_velocity = (right - left) / self.wheel_base

        self.heading = self._wrap_angle(self.heading + angular_velocity)
        self.x += math.cos(self.heading) * linear_velocity
        self.y += math.sin(self.heading) * linear_velocity

    def apply_action(self, action: int | Sequence[float]) -> None:
        """Apply either a discrete v0 action or v0.1 wheel-speed command."""

        if not isinstance(action, int):
            if len(action) != 2:
                raise ValueError("Continuous actions must be [left_speed, right_speed].")
            self.apply_wheel_speeds(float(action[0]), float(action[1]))
            return

        if action == 0:
            self.move_forward()
        elif action == 1:
            self.turn_left()
        elif action == 2:
            self.turn_right()
        elif action == 3:
            self.stop()
        else:
            raise ValueError(f"Unknown action {action}. Expected 0, 1, 2, or 3.")

    def touches_wall(self, arena_width: int, arena_height: int) -> bool:
        """Return True if the robot touches or crosses an arena wall."""

        return (
            self.x - self.radius < 0
            or self.x + self.radius > arena_width
            or self.y - self.radius < 0
            or self.y + self.radius > arena_height
        )

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Keep heading angle inside [-pi, pi]."""

        return (angle + math.pi) % (2 * math.pi) - math.pi
