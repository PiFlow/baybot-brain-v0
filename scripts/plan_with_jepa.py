"""Use a trained JEPA checkpoint for latent-space CEM planning."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from baybot_env import BaybotEnv
from baybot_env.jepa import ActionConditionedJEPA, CEMConfig, plan_action_cem, plan_continuous_action_cem


ACTION_NAMES = {
    0: "forward",
    1: "turn_left",
    2: "turn_right",
    3: "stop",
}


def load_model(checkpoint_path: Path, device: torch.device) -> ActionConditionedJEPA:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = ActionConditionedJEPA(**checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=PROJECT_ROOT / "models" / "baybot_jepa_world_model.pt")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--action-mode", choices=["discrete", "continuous"], default="continuous")
    parser.add_argument("--frame-stack", type=int, default=4)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.checkpoint, device)

    env = BaybotEnv(action_mode=args.action_mode, frame_stack=args.frame_stack)
    current_observation, _ = env.reset(seed=args.seed)
    goal_observation, _ = env.reset(seed=args.seed + 1)
    env.close()

    config = CEMConfig(horizon=args.horizon, num_samples=args.samples, iterations=args.iterations)
    if args.action_mode == "continuous":
        action, sequence = plan_continuous_action_cem(
            model=model,
            current_image=torch.from_numpy(current_observation),
            goal_image=torch.from_numpy(goal_observation),
            config=config,
            device=device,
        )
        print(f"First wheel-speed action: left={action[0]:.3f} right={action[1]:.3f}")
        print(f"Planned wheel-speed sequence: {sequence.tolist()}")
        return

    action, sequence = plan_action_cem(
        model=model,
        current_image=torch.from_numpy(current_observation),
        goal_image=torch.from_numpy(goal_observation),
        config=config,
        device=device,
    )

    action_names = [ACTION_NAMES[int(a)] for a in sequence.tolist()]
    print(f"First action: {action} ({ACTION_NAMES[action]})")
    print(f"Planned sequence: {action_names}")


if __name__ == "__main__":
    main()
