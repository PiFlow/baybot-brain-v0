# Codex Master Instructions

This file is the standing handoff for Codex agents working on Baybot Brain.
Read it before changing code.

## Project

Baybot Brain v0.1 is a beginner-friendly robotics and AI simulation. The core
loop is:

```text
camera-like vision input -> robot action -> simulated movement -> reward/cost -> latent world-model learning
```

Baybot is currently a simulated baby-like robot in a 2D square arena. It sees
preprocessed blurry image frames, moves with either discrete actions or
continuous left/right wheel speeds, and includes an action-conditioned JEPA
world-model prototype.

## Current Scope

- Keep v0.1 simulation-first.
- Do not add real hardware dependencies yet.
- Do not install, vendor, import, or depend on RoboClaw code in v0.1.
- Keep hardware work limited to clean abstractions in
  `baybot_env/hardware_interface.py`.
- Treat generated model checkpoints and output images as local artifacts, not
  source files.

## Repository Layout

```text
baybot_env/env.py                 Gymnasium environment
baybot_env/world.py               arena, target placement, rendering
baybot_env/robot.py               robot body, discrete actions, continuous wheel control
baybot_env/vision.py              OpenCV image preprocessing
baybot_env/rewards.py             reward calculation
baybot_env/jepa.py                JEPA encoder, predictor, EMA target, VICReg loss
baybot_env/hardware_interface.py  future hardware abstraction only
scripts/test_random_agent.py      random-action smoke test
scripts/inspect_observation.py    observation debug tool
scripts/train_ppo.py              PPO training script
scripts/play_trained_agent.py     trained-agent playback script
scripts/train_jepa_world_model.py JEPA world-model training script
scripts/plan_with_jepa.py         latent-space CEM planning demo
tests/                            pytest coverage
```

## Setup Commands

Use Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Verification Commands

Run the tests before and after meaningful changes:

```bash
pytest
```

Run the random-agent smoke test after environment, robot, reward, or world
changes:

```bash
python3 scripts/test_random_agent.py
```

Create a sample processed observation after vision or rendering changes:

```bash
python3 scripts/inspect_observation.py
```

Use the fast JEPA smoke test after world-model changes:

```bash
python3 scripts/train_jepa_world_model.py --transitions 128 --epochs 1 --latent-dim 48 --encoder-depth 1 --predictor-depth 1
```

## Coding Rules

- Prefer small, understandable changes over broad rewrites.
- Keep beginner readability high: clear names, compact functions, and only
  useful comments.
- Match existing style: type hints, dataclasses where already used, and explicit
  validation for user-facing options.
- Add or update tests when behavior changes.
- Keep image observations shaped as `(84, 84, frame_stack)` unless a task
  explicitly changes the observation contract.
- Preserve Gymnasium API compatibility: `reset()` returns `(observation, info)`;
  `step()` returns `(observation, reward, terminated, truncated, info)`.
- Do not commit `.venv`, `models`, `outputs`, caches, logs, or generated
  checkpoints.

## Current Known Limitations

- Camera input is currently a top-down view of the full arena.
- PPO still defaults to the older discrete action setup.
- JEPA planning is prototype-only and trained from random simulated rollouts.
- There are no obstacles, haptic sensors, audio sensors, proprioceptive sensors,
  or real robot hardware integrations yet.

## Suggested First Online Codex Task

After the GitHub repository is created and connected to Codex, ask:

```text
Read README.md and Codex.md, then run the test suite. After that, propose the
smallest next improvement for Baybot Brain v0.1 and implement it with tests.
Keep v0.1 simulation-only and do not add hardware dependencies.
```

Good first improvements include:

- Add a test that continuous wheel-speed actions are clipped to `[-1, 1]`.
- Add an obstacle-free curriculum option to spawn targets at controlled
  distances.
- Add a short script flag for faster PPO smoke tests.
- Add a simple metric to JEPA training that reports latent standard deviation.

## Project Direction

Near-term work should improve the simulated learning loop before hardware:

1. Strengthen tests around environment reset/step contracts.
2. Make continuous control and frame stacking the main v0.1 path.
3. Improve reward shaping and basic exploration signals.
4. Add simple obstacles only after the base loop is stable.
5. Keep future hardware interfaces clean and optional.
