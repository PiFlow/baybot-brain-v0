"""Run Baybot with random actions to prove the simulation loop works."""

from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from baybot_env import BaybotEnv


def main() -> None:
    env = BaybotEnv(render_mode=None)
    episodes = 5

    for episode in range(episodes):
        observation, info = env.reset(seed=episode)
        total_reward = 0.0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = env.action_space.sample()
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        outcome = "target reached" if info["target_reached"] else "wall hit" if info["wall_hit"] else "timeout"
        print(
            f"Episode {episode + 1}: reward={total_reward:.2f}, "
            f"steps={info['step']}, outcome={outcome}"
        )

    env.close()
    print("Random-agent test finished without crashing.")


if __name__ == "__main__":
    main()
