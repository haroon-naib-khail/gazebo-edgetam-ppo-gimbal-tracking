import numpy as np
from gymnasium import spaces


# SG90 joint limits in radians
YAW_LIMIT = 1.5708
PITCH_LIMIT = 1.309


# Five observations:
# [error_x, error_y, yaw, pitch, visible]

observation_space = spaces.Box(
    low=np.array(
        [-1.0, -1.0, -YAW_LIMIT, -PITCH_LIMIT, 0.0],
        dtype=np.float32,
    ),
    high=np.array(
        [1.0, 1.0, YAW_LIMIT, PITCH_LIMIT, 1.0],
        dtype=np.float32,
    ),
    dtype=np.float32,
)


# Two normalized actions:
# [yaw_action, pitch_action]

action_space = spaces.Box(
    low=-1.0,
    high=1.0,
    shape=(2,),
    dtype=np.float32,
)


if __name__ == "__main__":
    print("Observation space:", observation_space)
    print("Action space:", action_space)

    # Example observation from your successful Step 7 test
    observation = np.array(
        [0.303, -0.662, 0.0, 0.0, 1.0],
        dtype=np.float32,
    )

    print("\nExample observation:", observation)

    print(
        "Observation valid:",
        observation_space.contains(observation),
    )

    # Generate an action for testing only.
    # This does NOT move the camera.
    action = action_space.sample()

    print("\nSample action:", action)

    print(
        "Action valid:",
        action_space.contains(action),
    )

    assert observation_space.shape == (5,)
    assert action_space.shape == (2,)
    assert observation_space.contains(observation)
    assert action_space.contains(action)

    print("\n[OK] RL spaces validated successfully.")