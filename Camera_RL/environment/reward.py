import numpy as np


def calculate_reward(observation, action=None):
    """
    Calculate the reward for SG90 camera tracking.

    Observation:
        [error_x, error_y, yaw, pitch, visible]

    Action:
        [yaw_action, pitch_action]

    Returns:
        float reward
    """

    observation = np.asarray(
        observation,
        dtype=np.float32,
    )

    if observation.shape != (5,):
        raise ValueError(
            "Observation must contain 5 values."
        )

    error_x = float(observation[0])
    error_y = float(observation[1])
    visible = observation[4] >= 0.5

    # -----------------------------------------
    # 1. TARGET LOSS PENALTY
    # -----------------------------------------

    if not visible:
        return -2.0

    # -----------------------------------------
    # 2. DISTANCE FROM IMAGE CENTER
    # -----------------------------------------

    distance = np.hypot(
        error_x,
        error_y,
    ) / np.sqrt(2.0)

    # Center = highest reward
    # Far away = lower reward

    tracking_reward = 1.0 - 2.0 * distance

    # -----------------------------------------
    # 3. ADDITIONAL CENTER BONUS
    # -----------------------------------------

    center_bonus = 0.0

    if distance < 0.2:
        center_bonus = 0.25 * (
            1.0 - distance / 0.2
        )

    # -----------------------------------------
    # 4. SMALL MOVEMENT PENALTY
    # -----------------------------------------

    movement_penalty = 0.0

    if action is not None:

        action = np.asarray(
            action,
            dtype=np.float32,
        )

        if (
            action.shape != (2,)
            or not np.all(np.isfinite(action))
        ):
            raise ValueError(
                "Action must contain two finite values."
            )

        movement_penalty = (
            0.02 * np.mean(action ** 2)
        )

    # -----------------------------------------
    # FINAL REWARD
    # -----------------------------------------

    reward = (
        tracking_reward
        + center_bonus
        - movement_penalty
    )

    return float(reward)


if __name__ == "__main__":

    print("SG90 RL REWARD TEST")
    print("-" * 40)

    centered = np.array(
        [0.0, 0.0, 0.0, 0.3, 1.0],
        dtype=np.float32,
    )

    near_center = np.array(
        [0.1, -0.1, 0.0, 0.3, 1.0],
        dtype=np.float32,
    )

    far_from_center = np.array(
        [0.0, -0.9, 0.0, 0.3, 1.0],
        dtype=np.float32,
    )

    target_lost = np.array(
        [0.0, 0.0, 0.0, 0.3, 0.0],
        dtype=np.float32,
    )

    results = {
        "Centered": calculate_reward(centered),
        "Near center": calculate_reward(near_center),
        "Far from center": calculate_reward(
            far_from_center
        ),
        "Target lost": calculate_reward(target_lost),
    }

    for name, reward in results.items():
        print(f"{name:20s}: {reward:+.4f}")

    assert (
        results["Centered"]
        > results["Near center"]
        > results["Far from center"]
        > results["Target lost"]
    )

    # Moving unnecessarily should have
    # a slightly lower reward than staying still.
    stationary_reward = calculate_reward(
        centered,
        action=[0.0, 0.0],
    )

    moving_reward = calculate_reward(
        centered,
        action=[0.5, -0.5],
    )

    assert stationary_reward > moving_reward

    print("-" * 40)
    print("[OK] Reward function tests passed.")