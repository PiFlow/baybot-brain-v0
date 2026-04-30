"""Reward calculation for the Baybot v0 learning loop."""

from __future__ import annotations


def calculate_reward(
    previous_distance: float,
    current_distance: float,
    reached_target: bool,
    hit_wall: bool,
) -> float:
    """Return reward for one step.

    The distance shaping reward teaches a beginner-friendly idea: moving closer
    is slightly good, moving farther away is slightly bad, reaching food is very
    good, and crashing into a wall is very bad.
    """

    reward = -0.01
    distance_delta = previous_distance - current_distance
    reward += 0.01 * distance_delta

    if reached_target:
        reward += 10.0

    if hit_wall:
        reward -= 10.0

    return float(reward)
