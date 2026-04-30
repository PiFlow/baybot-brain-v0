from numbers import Real

from baybot_env import BaybotEnv


def test_env_step_returns_gymnasium_tuple():
    env = BaybotEnv()
    env.reset(seed=123)

    observation, reward, terminated, truncated, info = env.step(0)

    assert observation.shape == (84, 84, 1)
    assert isinstance(reward, Real)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

    env.close()


def test_continuous_env_uses_frame_stack():
    env = BaybotEnv(action_mode="continuous", frame_stack=4)
    observation, _ = env.reset(seed=123)

    next_observation, reward, terminated, truncated, info = env.step([0.5, 0.2])

    assert observation.shape == (84, 84, 4)
    assert next_observation.shape == (84, 84, 4)
    assert isinstance(reward, Real)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)

    env.close()
