"""Gymnasium environment for Baybot Brain v0/v0.1."""

from __future__ import annotations

from collections import deque
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from baybot_env.rewards import calculate_reward
from baybot_env.vision import preprocess_frame
from baybot_env.world import World


class BaybotEnv(gym.Env):
    """Minimal image-based sensorimotor loop for a baby-like robot.

    The default action mode remains the v0 four-action setup. v0.1 can opt into
    continuous left/right wheel speeds and stacked visual frames for latent
    world-model learning.
    """

    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 30}

    def __init__(
        self,
        render_mode: Optional[str] = None,
        arena_width: int = 500,
        arena_height: int = 500,
        max_steps: int = 500,
        action_mode: str = "discrete",
        frame_stack: int = 1,
    ) -> None:
        super().__init__()

        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode}.")
        if frame_stack < 1:
            raise ValueError("frame_stack must be at least 1.")

        self.render_mode = render_mode
        self.world = World(arena_width=arena_width, arena_height=arena_height)
        self.max_steps = max_steps
        self.action_mode = action_mode
        self.frame_stack = frame_stack
        self.current_step = 0
        self.previous_distance = 0.0
        self.rng = np.random.default_rng()
        self._frames: deque[np.ndarray] = deque(maxlen=frame_stack)

        if action_mode == "discrete":
            self.action_space = spaces.Discrete(4)
        elif action_mode == "continuous":
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        else:
            raise ValueError("action_mode must be 'discrete' or 'continuous'.")
        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(84, 84, frame_stack),
            dtype=np.uint8,
        )

        self._pygame = None
        self._screen = None
        self._clock = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict[str, Any]] = None):
        """Start a new episode and return the first camera observation."""

        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.current_step = 0
        self.world.reset(self.rng)
        self.previous_distance = self.world.distance_to_target()

        frame = self._get_frame()
        self._frames.clear()
        for _ in range(self.frame_stack):
            self._frames.append(frame)

        observation = self._get_observation()
        info = {
            "distance_to_target": self.previous_distance,
            "target_reached": False,
            "wall_hit": False,
        }
        return observation, info

    def step(self, action: int | np.ndarray):
        """Apply an action, advance the world, and return Gymnasium step data."""

        if self.world.robot is None:
            raise RuntimeError("Call reset() before step().")

        self.current_step += 1
        self.world.robot.apply_action(self._normalize_action(action))

        current_distance = self.world.distance_to_target()
        reached_target = self.world.target_reached()
        hit_wall = self.world.wall_hit()

        reward = calculate_reward(
            previous_distance=self.previous_distance,
            current_distance=current_distance,
            reached_target=reached_target,
            hit_wall=hit_wall,
        )
        self.previous_distance = current_distance

        terminated = bool(reached_target or hit_wall)
        truncated = bool(self.current_step >= self.max_steps and not terminated)

        self._frames.append(self._get_frame())
        observation = self._get_observation()
        info = {
            "distance_to_target": current_distance,
            "target_reached": bool(reached_target),
            "wall_hit": bool(hit_wall),
            "step": self.current_step,
        }

        if self.render_mode == "human":
            self.render()

        return observation, reward, terminated, truncated, info

    def render(self, mode: Optional[str] = None):
        """Render the world.

        mode="rgb_array" returns an RGB NumPy frame.
        mode="human" opens a small Pygame window.

        Gymnasium normally chooses the mode in __init__(render_mode=...), but
        accepting a mode here keeps v0 friendly for beginners trying things in
        a Python shell.
        """

        selected_mode = mode or self.render_mode or "rgb_array"
        if selected_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render mode {selected_mode}.")

        rgb_frame = self.world.render_rgb_array()

        if selected_mode == "human":
            self._render_human(rgb_frame)

        return rgb_frame

    def close(self) -> None:
        """Close any human display window."""

        if self._pygame is not None:
            self._pygame.quit()
            self._pygame = None
            self._screen = None
            self._clock = None

    def _get_observation(self) -> np.ndarray:
        """Return Baybot's stacked visual input."""

        if not self._frames:
            self._frames.append(self._get_frame())
        return np.concatenate(tuple(self._frames), axis=2)

    def _get_frame(self) -> np.ndarray:
        """Render then preprocess one frame into Baybot's visual input."""

        return preprocess_frame(self.world.render_rgb_array())

    def _normalize_action(self, action: int | np.ndarray) -> int | np.ndarray:
        if self.action_mode == "discrete":
            return int(action)
        action_array = np.asarray(action, dtype=np.float32)
        if action_array.shape != (2,):
            raise ValueError(f"Continuous action must have shape (2,), got {action_array.shape}.")
        return np.clip(action_array, -1.0, 1.0)

    def _render_human(self, rgb_frame: np.ndarray) -> None:
        """Show the simulation in a Pygame window."""

        if self._pygame is None:
            import pygame

            self._pygame = pygame
            self._pygame.init()
            self._screen = self._pygame.display.set_mode(
                (self.world.arena_width, self.world.arena_height)
            )
            self._pygame.display.set_caption("Baybot Brain v0.1")
            self._clock = self._pygame.time.Clock()

        for event in self._pygame.event.get():
            if event.type == self._pygame.QUIT:
                self.close()
                return

        surface = self._pygame.surfarray.make_surface(np.transpose(rgb_frame, (1, 0, 2)))
        self._screen.blit(surface, (0, 0))
        self._pygame.display.flip()
        self._clock.tick(self.metadata["render_fps"])
