# Baybot Brain v0.1

Baybot Brain v0.1 is a tiny beginner-friendly robotics/AI simulation. It proves the smallest useful learning loop:

```text
camera-like vision input -> robot action -> simulated movement -> reward/cost -> latent world-model learning
```

Baybot is a simple baby-like robot in a 2D square arena. It sees blurry stacked image frames of the world, moves with continuous left/right wheel speeds in v0.1, and can train a JEPA-style world model that predicts the next latent state from the current observation and action.

## What This Is Not

Baybot Brain v0.1 is not a full artificial-life system, physical robot, ROS project, Gazebo/PyBullet/MuJoCo simulation, LLM agent, consciousness simulation, or hardware-control project.

The v0 code intentionally does not include RoboClaw, Raspberry Pi, Arduino, camera hardware, motor drivers, or real robot dependencies.

## Installation

Use Python 3.10 or newer.

```bash
cd baybot-brain-v0
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run The Random Agent

Run this before training. It checks that the simulation loop works without crashing.

```bash
python3 scripts/test_random_agent.py
```

## Inspect The Observation

This saves Baybot's processed "blurry baby vision" image to `outputs/sample_observation.png`.

```bash
python3 scripts/inspect_observation.py
```

## Train PPO

This starts PPO training and saves the model to `models/baybot_ppo_v0.zip`.

```bash
python3 scripts/train_ppo.py
```

The default `50_000` training steps are only a first test. Image-based reinforcement learning may need more steps and reward tuning.

## Train The JEPA World Model

This trains an action-conditioned Joint Embedding Predictive Architecture on random Baybot rollouts and saves it to `models/baybot_jepa_world_model.pt`. The v0.1 default uses continuous wheel-speed actions and four stacked frames.

```bash
python3 scripts/train_jepa_world_model.py
```

For a faster smoke test, use a smaller model and fewer transitions:

```bash
python3 scripts/train_jepa_world_model.py --transitions 128 --epochs 1 --latent-dim 48 --encoder-depth 1 --predictor-depth 1
```

The JEPA prototype includes:

- a ViT-S/16 style image encoder with 384-dimensional latents by default
- an EMA target encoder
- a transformer predictor conditioned on the action
- VICReg invariance, variance, and covariance losses to reduce collapse risk
- continuous action-conditioned dynamics for v0.1 wheel-speed control
- frame stacking as a small short-term memory signal

## Research Mapping

The V0.1 update adapts the JEPA/world-model research note into Baybot at prototype scale:

- Perception: blurry visual observations are encoded into latent state vectors.
- Short-term memory: frame stacking gives the encoder recent motion context.
- World model: the action-conditioned JEPA predicts the next latent state instead of reconstructing pixels.
- Collapse prevention: VICReg keeps the latent space informative through invariance, variance, and covariance losses.
- Target stability: the target encoder is updated with EMA.
- Actor/planning mode: CEM searches action sequences in latent space and applies the first action.

After training, run a latent-space Cross-Entropy Method planning pass:

```bash
python3 scripts/plan_with_jepa.py
```

## Play A Trained Model

After training:

```bash
python3 scripts/play_trained_agent.py
```

This loads the saved PPO model, runs a few episodes, opens a simple display window, and prints each episode result.

## Project Structure

```text
baybot_env/env.py                 Gymnasium environment
baybot_env/world.py               arena, target placement, rendering
baybot_env/robot.py               robot body, discrete actions, continuous wheel control
baybot_env/vision.py              OpenCV image preprocessing
baybot_env/rewards.py             reward calculation
baybot_env/hardware_interface.py  future hardware abstraction only
scripts/test_random_agent.py      random-action smoke test
scripts/inspect_observation.py    observation debug tool
scripts/train_ppo.py              PPO training script
scripts/play_trained_agent.py     trained-agent playback script
scripts/train_jepa_world_model.py JEPA world-model training script
scripts/plan_with_jepa.py         latent-space CEM planning demo
tests/                            basic pytest checks
```

## Current Limitations

- Camera input is a top-down image of the whole arena.
- PPO still uses the older discrete action setup by default.
- No obstacles yet.
- JEPA planning is prototype-only and currently trained from random simulated rollouts.
- No touch, haptic, audio, or proprioceptive sensors yet.
- No physical robot hardware support in v0.1.
- No RoboClaw dependency in v0.1.

## Hardware Extension Path

`baybot_env/hardware_interface.py` contains a small motor-controller interface so a future hardware version can add real motor support without changing the learning code shape.

RoboClaw or similar motor-controller code may be useful later for:

- controlling left and right DC motors
- calibrating motor speed
- reading encoder feedback
- matching simulated wheel-speed commands to real hardware
- correcting drift between left and right wheels

For v0.1, RoboClaw is future-only. Do not install, import, vendor, or depend on a RoboClaw repository.

## Roadmap

### v0

- 2D simulated robot
- blurry top-down vision
- discrete actions
- PPO training

### v0.1

- continuous wheel-speed control
- frame stacking
- action-conditioned JEPA world model
- latent-space CEM planning

### v0.2

- egocentric camera view
- obstacle avoidance
- curiosity/exploration reward

### v0.3

- simulated haptic/touch sensors
- body contact map

### v1 hardware

- Raspberry Pi or microcontroller bridge
- real camera
- motor controller integration
- possible RoboClaw adapter
- encoder calibration
- sim-to-real calibration
