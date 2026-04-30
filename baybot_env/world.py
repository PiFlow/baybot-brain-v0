"""2D arena state and drawing helpers for Baybot Brain v0."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from baybot_env.robot import Robot


@dataclass
class Target:
    x: float
    y: float
    radius: float = 12.0


class World:
    """A simple square world containing one robot and one target."""

    def __init__(
        self,
        arena_width: int = 500,
        arena_height: int = 500,
        robot_radius: int = 15,
        target_radius: int = 12,
    ) -> None:
        self.arena_width = arena_width
        self.arena_height = arena_height
        self.robot_radius = robot_radius
        self.target_radius = target_radius
        self.robot: Optional[Robot] = None
        self.target: Optional[Target] = None

    def reset(self, rng: np.random.Generator) -> None:
        """Place robot and target randomly without overlap."""

        robot_x, robot_y = self._random_valid_point(rng, self.robot_radius)
        robot_heading = float(rng.uniform(-math.pi, math.pi))
        self.robot = Robot(robot_x, robot_y, robot_heading, self.robot_radius)

        for _ in range(1_000):
            target_x, target_y = self._random_valid_point(rng, self.target_radius)
            self.target = Target(target_x, target_y, self.target_radius)
            if not self.target_reached():
                return

        raise RuntimeError("Could not place target away from robot.")

    def distance_to_target(self) -> float:
        """Distance between robot center and target center."""

        assert self.robot is not None
        assert self.target is not None
        return float(math.hypot(self.robot.x - self.target.x, self.robot.y - self.target.y))

    def target_reached(self) -> bool:
        """Return True when the robot body touches the target."""

        assert self.robot is not None
        assert self.target is not None
        return self.distance_to_target() <= self.robot.radius + self.target.radius

    def wall_hit(self) -> bool:
        """Return True if the robot touches or crosses the arena boundary."""

        assert self.robot is not None
        return self.robot.touches_wall(self.arena_width, self.arena_height)

    def render_rgb_array(self) -> np.ndarray:
        """Draw the top-down simulation frame as an RGB image.

        For v0 this whole-arena top-down view is Baybot's "camera." A future
        version can crop/rotate this into an egocentric first-person camera.
        """

        assert self.robot is not None
        assert self.target is not None

        frame = np.full((self.arena_height, self.arena_width, 3), 245, dtype=np.uint8)

        cv2.rectangle(
            frame,
            (0, 0),
            (self.arena_width - 1, self.arena_height - 1),
            color=(0, 0, 0),
            thickness=2,
        )

        cv2.circle(
            frame,
            (int(round(self.target.x)), int(round(self.target.y))),
            int(self.target.radius),
            color=(40, 180, 70),
            thickness=-1,
        )

        robot_center = (int(round(self.robot.x)), int(round(self.robot.y)))
        cv2.circle(frame, robot_center, int(self.robot.radius), color=(50, 120, 220), thickness=-1)
        cv2.circle(frame, robot_center, int(self.robot.radius), color=(10, 45, 90), thickness=2)

        heading_end = (
            int(round(self.robot.x + math.cos(self.robot.heading) * self.robot.radius * 1.7)),
            int(round(self.robot.y + math.sin(self.robot.heading) * self.robot.radius * 1.7)),
        )
        cv2.line(frame, robot_center, heading_end, color=(0, 0, 0), thickness=3)

        return frame

    def _random_valid_point(self, rng: np.random.Generator, radius: float) -> tuple[float, float]:
        """Sample a point far enough from the walls for a circle of this radius."""

        x = float(rng.uniform(radius, self.arena_width - radius))
        y = float(rng.uniform(radius, self.arena_height - radius))
        return x, y
