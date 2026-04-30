import numpy as np

from baybot_env import BaybotEnv


def test_env_reset_returns_observation_and_info():
    env = BaybotEnv()
    observation, info = env.reset(seed=123)

    assert observation.shape == (84, 84, 1)
    assert observation.dtype == np.uint8
    assert isinstance(info, dict)

    env.close()
