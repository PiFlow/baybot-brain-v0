"""Load and watch a trained Baybot PPO agent."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecTransposeImage

from baybot_env import BaybotEnv


def make_env() -> BaybotEnv:
    return BaybotEnv(render_mode="human")


def main() -> None:
    model_path = PROJECT_ROOT / "models" / "baybot_ppo_v0.zip"
    if not model_path.exists():
        raise FileNotFoundError(
            f"No model found at {model_path}. Run scripts/train_ppo.py first."
        )

    env = DummyVecEnv([make_env])
    env = VecTransposeImage(env)
    model = PPO.load(model_path, env=env)

    episodes = 3
    for episode in range(episodes):
        observation = env.reset()
        total_reward = 0.0

        while True:
            action, _state = model.predict(observation, deterministic=True)
            observation, rewards, dones, infos = env.step(action)
            total_reward += float(rewards[0])

            if bool(dones[0]):
                info = infos[0]
                outcome = (
                    "target reached"
                    if info.get("target_reached")
                    else "wall hit"
                    if info.get("wall_hit")
                    else "timeout"
                )
                print(
                    f"Episode {episode + 1}: reward={total_reward:.2f}, "
                    f"steps={info.get('step')}, outcome={outcome}"
                )
                break

    env.close()


if __name__ == "__main__":
    main()
