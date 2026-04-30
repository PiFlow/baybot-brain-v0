"""Train a PPO agent on BaybotEnv."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from baybot_env import BaybotEnv


def make_env() -> BaybotEnv:
    return BaybotEnv()


def main() -> None:
    # Check the raw Gymnasium environment before wrapping it for training.
    check_env(BaybotEnv(), warn=True)

    env = DummyVecEnv([make_env])
    env = VecTransposeImage(env)

    # 50,000 steps is only a starting point. Image-based RL often needs more.
    model = PPO("CnnPolicy", env, verbose=1, n_steps=512, batch_size=64)
    model.learn(total_timesteps=50_000)

    model_dir = PROJECT_ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    model.save(model_dir / "baybot_ppo_v0")
    env.close()

    print(f"Saved trained model to {model_dir / 'baybot_ppo_v0.zip'}")


if __name__ == "__main__":
    main()
