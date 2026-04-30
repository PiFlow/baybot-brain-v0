"""Train an action-conditioned JEPA world model from Baybot rollouts."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from baybot_env import BaybotEnv
from baybot_env.jepa import ActionConditionedJEPA, VICRegLoss, collect_trainable_parameters


def collect_random_transitions(
    num_transitions: int,
    seed: int,
    max_episode_steps: int,
    action_mode: str,
    frame_stack: int,
) -> TensorDataset:
    """Collect (observation_t, action_t, observation_t+1) tuples."""

    env = BaybotEnv(max_steps=max_episode_steps, action_mode=action_mode, frame_stack=frame_stack)
    rng = np.random.default_rng(seed)
    context_frames: list[np.ndarray] = []
    actions: list[int | np.ndarray] = []
    target_frames: list[np.ndarray] = []

    observation, _ = env.reset(seed=seed)
    while len(actions) < num_transitions:
        if action_mode == "discrete":
            action = int(rng.integers(env.action_space.n))
        else:
            action = rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
        next_observation, _, terminated, truncated, _ = env.step(action)

        context_frames.append(observation)
        actions.append(action)
        target_frames.append(next_observation)

        if terminated or truncated:
            observation, _ = env.reset(seed=int(rng.integers(1_000_000)))
        else:
            observation = next_observation

    env.close()
    action_tensor = (
        torch.from_numpy(np.stack(actions))
        if action_mode == "continuous"
        else torch.tensor(actions, dtype=torch.long)
    )
    return TensorDataset(
        torch.from_numpy(np.stack(context_frames)),
        action_tensor,
        torch.from_numpy(np.stack(target_frames)),
    )


def train(args: argparse.Namespace) -> Path:
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)

    dataset = collect_random_transitions(
        num_transitions=args.transitions,
        seed=args.seed,
        max_episode_steps=args.max_episode_steps,
        action_mode=args.action_mode,
        frame_stack=args.frame_stack,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=args.batch_size > 1,
        num_workers=0,
    )

    model = ActionConditionedJEPA(
        latent_dim=args.latent_dim,
        action_dim=4 if args.action_mode == "discrete" else 2,
        image_channels=args.frame_stack,
        encoder_depth=args.encoder_depth,
        predictor_depth=args.predictor_depth,
    ).to(device)
    criterion = VICRegLoss(
        inv_coeff=args.inv_coeff,
        var_coeff=args.var_coeff,
        cov_coeff=args.cov_coeff,
    )
    optimizer = torch.optim.AdamW(
        collect_trainable_parameters(model),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    model.train()
    for epoch in range(1, args.epochs + 1):
        totals = {"loss": 0.0, "inv_loss": 0.0, "var_loss": 0.0, "cov_loss": 0.0}
        batches = 0

        for context, action, target in loader:
            context = context.to(device)
            action = action.to(device)
            target = target.to(device)

            z_pred = model(context, action)
            with torch.no_grad():
                z_target = model.encode_target(target)

            loss, metrics = criterion(z_pred, z_target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(collect_trainable_parameters(model), args.grad_clip)
            optimizer.step()
            model.update_target_encoder(momentum=args.ema_momentum)

            for key in totals:
                totals[key] += float(metrics[key].cpu())
            batches += 1

        summary = " ".join(f"{key}={value / batches:.4f}" for key, value in totals.items())
        print(f"epoch={epoch:03d} {summary}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "baybot_jepa_world_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": vars(args),
            "model_kwargs": {
                "latent_dim": args.latent_dim,
                "action_dim": 4 if args.action_mode == "discrete" else 2,
                "image_channels": args.frame_stack,
                "encoder_depth": args.encoder_depth,
                "predictor_depth": args.predictor_depth,
            },
        },
        checkpoint_path,
    )
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transitions", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--latent-dim", type=int, default=384)
    parser.add_argument("--encoder-depth", type=int, default=12)
    parser.add_argument("--predictor-depth", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-momentum", type=float, default=0.99)
    parser.add_argument("--inv-coeff", type=float, default=25.0)
    parser.add_argument("--var-coeff", type=float, default=25.0)
    parser.add_argument("--cov-coeff", type=float, default=1.0)
    parser.add_argument("--max-episode-steps", type=int, default=500)
    parser.add_argument("--action-mode", choices=["discrete", "continuous"], default="continuous")
    parser.add_argument("--frame-stack", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models")
    return parser.parse_args()


def main() -> None:
    checkpoint_path = train(parse_args())
    print(f"Saved JEPA checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    main()
