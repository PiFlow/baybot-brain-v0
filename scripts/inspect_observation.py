"""Save and print details for one processed Baybot observation."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from baybot_env import BaybotEnv


def main() -> None:
    env = BaybotEnv()
    observation, info = env.reset(seed=0)

    output_dir = PROJECT_ROOT / "outputs"
    output_dir.mkdir(exist_ok=True)
    output_path = output_dir / "sample_observation.png"
    cv2.imwrite(str(output_path), observation[:, :, 0])

    print(f"Observation shape: {observation.shape}")
    print(f"Observation dtype: {observation.dtype}")
    print(f"Observation min/max: {observation.min()} / {observation.max()}")
    print(f"Saved sample observation to: {output_path}")

    env.close()


if __name__ == "__main__":
    main()
