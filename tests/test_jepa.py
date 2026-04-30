import torch

from baybot_env.jepa import (
    ActionConditionedJEPA,
    CEMConfig,
    VICRegLoss,
    plan_action_cem,
    plan_continuous_action_cem,
)


def test_vicreg_loss_returns_scalar_and_metrics():
    loss_fn = VICRegLoss()
    z_pred = torch.randn(8, 32)
    z_target = torch.randn(8, 32)

    loss, metrics = loss_fn(z_pred, z_target)

    assert loss.ndim == 0
    assert set(metrics) == {"loss", "inv_loss", "var_loss", "cov_loss"}


def test_action_conditioned_jepa_forward_and_ema_update():
    model = ActionConditionedJEPA(
        latent_dim=48,
        action_dim=4,
        encoder_depth=1,
        predictor_depth=1,
    )
    context = torch.randint(0, 256, (2, 84, 84, 1), dtype=torch.uint8)
    target = torch.randint(0, 256, (2, 84, 84, 1), dtype=torch.uint8)
    actions = torch.tensor([0, 2])

    prediction = model(context, actions)
    target_embedding = model.encode_target(target)
    model.update_target_encoder(momentum=0.99)

    assert prediction.shape == (2, 48)
    assert target_embedding.shape == (2, 48)


def test_cem_planner_returns_discrete_action_sequence():
    model = ActionConditionedJEPA(
        latent_dim=48,
        action_dim=4,
        encoder_depth=1,
        predictor_depth=1,
    )
    current = torch.randint(0, 256, (84, 84, 1), dtype=torch.uint8)
    goal = torch.randint(0, 256, (84, 84, 1), dtype=torch.uint8)

    action, sequence = plan_action_cem(
        model,
        current,
        goal,
        config=CEMConfig(horizon=3, num_samples=8, elite_fraction=0.25, iterations=2),
    )

    assert action in {0, 1, 2, 3}
    assert sequence.shape == (3,)


def test_continuous_cem_planner_returns_wheel_speed_sequence():
    model = ActionConditionedJEPA(
        latent_dim=48,
        action_dim=2,
        image_channels=4,
        encoder_depth=1,
        predictor_depth=1,
    )
    current = torch.randint(0, 256, (84, 84, 4), dtype=torch.uint8)
    goal = torch.randint(0, 256, (84, 84, 4), dtype=torch.uint8)

    action, sequence = plan_continuous_action_cem(
        model,
        current,
        goal,
        config=CEMConfig(horizon=3, num_samples=8, elite_fraction=0.25, iterations=2),
    )

    assert action.shape == (2,)
    assert sequence.shape == (3, 2)
    assert torch.all(action >= -1.0)
    assert torch.all(action <= 1.0)
