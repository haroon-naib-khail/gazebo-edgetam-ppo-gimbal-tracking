import numpy as np


IMAGE_WIDTH = 768
IMAGE_HEIGHT = 432

CENTER_X = IMAGE_WIDTH / 2
CENTER_Y = IMAGE_HEIGHT / 2


def get_target_observation(box):
    """
    Convert an EdgeTAM bounding box into an RL observation.

    EdgeTAM box format:
        (x, y, width, height)

    Returns:
        [error_x, error_y, visible]

    error_x:
        -1 = left
         0 = center
        +1 = right

    error_y:
        -1 = top
         0 = center
        +1 = bottom

    visible:
         1 = target detected
         0 = target not detected
    """

    if box is None:
        return np.array(
            [0.0, 0.0, 0.0],
            dtype=np.float32
        )

    x, y, w, h = box

    if w <= 0 or h <= 0:
        return np.array(
            [0.0, 0.0, 0.0],
            dtype=np.float32
        )

    # Calculate target center
    target_x = x + w / 2
    target_y = y + h / 2

    # Normalize position error to [-1, 1]
    error_x = (target_x - CENTER_X) / CENTER_X
    error_y = (target_y - CENTER_Y) / CENTER_Y

    error_x = np.clip(error_x, -1.0, 1.0)
    error_y = np.clip(error_y, -1.0, 1.0)

    return np.array(
        [error_x, error_y, 1.0],
        dtype=np.float32
    )