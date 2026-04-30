"""OpenCV preprocessing for Baybot's simple image observation."""

from __future__ import annotations

import cv2
import numpy as np


def preprocess_frame(rgb_frame: np.ndarray, output_size: tuple[int, int] = (84, 84)) -> np.ndarray:
    """Convert an RGB frame into Baybot's blurry baby-vision observation.

    Stable-Baselines3 works well with uint8 image observations, so v0 returns
    values from 0 to 255 with shape (84, 84, 1).
    """

    if rgb_frame.ndim != 3 or rgb_frame.shape[2] != 3:
        raise ValueError("Expected an RGB frame with shape (height, width, 3).")

    grayscale = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY)
    resized = cv2.resize(grayscale, output_size, interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, ksize=(3, 3), sigmaX=0)
    observation = blurred[..., np.newaxis].astype(np.uint8)
    return observation
