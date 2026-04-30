import numpy as np

from baybot_env.vision import preprocess_frame


def test_preprocess_frame_shape_and_dtype():
    rgb_frame = np.full((500, 500, 3), 255, dtype=np.uint8)

    observation = preprocess_frame(rgb_frame)

    assert observation.shape == (84, 84, 1)
    assert observation.dtype == np.uint8
