import gymnasium as gym
import numpy as np

from gymnasium import spaces

from observation.target_motion import TargetMotionObserver


class TargetMotionWrapper(gym.ObservationWrapper):
    """
    Extend the existing 5-value camera observation
    into a 7-value observation for PPO.

    Input:
        [error_x, error_y, yaw, pitch, visible]

    Output:
        [
            error_x,
            error_y,
            yaw,
            pitch,
            visible,
            delta_error_x,
            delta_error_y
        ]
    """

    def __init__(self, env):

        super().__init__(env)

        if not isinstance(
            env.observation_space,
            spaces.Box,
        ):
            raise ValueError(
                "Expected a Gymnasium Box observation space."
            )

        if env.observation_space.shape != (5,):
            raise ValueError(
                "Expected a 5-value observation space."
            )

        self.motion_observer = TargetMotionObserver()

        # Original observation limits
        old_low = env.observation_space.low
        old_high = env.observation_space.high

        # Motion values are clipped to [-1, 1]
        motion_low = np.array(
            [-1.0, -1.0],
            dtype=np.float32,
        )

        motion_high = np.array(
            [1.0, 1.0],
            dtype=np.float32,
        )

        # New 7-dimensional observation space
        self.observation_space = spaces.Box(
            low=np.concatenate(
                [old_low, motion_low]
            ).astype(np.float32),

            high=np.concatenate(
                [old_high, motion_high]
            ).astype(np.float32),

            dtype=np.float32,
        )

    def reset(self, **kwargs):
        """
        Clear motion history before every episode.
        """

        self.motion_observer.reset()

        return super().reset(**kwargs)

    def observation(self, observation):
        """
        Convert a 5-value observation into 7 values.
        """

        extended = self.motion_observer.update(
            observation
        )

        return extended


# ==================================================
# OFFLINE TEST
# ==================================================

if __name__ == "__main__":

    from environment.camera_env import CameraTrackingEnv

    print("=" * 50)
    print("STEP 35 - GYMNASIUM MOTION WRAPPER TEST")
    print("=" * 50)

    # Simulated observations from the existing
    # 5-value RL observation system.
    samples = [
        [0.20, -0.50, 0.0, 0.30, 1.0],
        [0.30, -0.35, 0.0, 0.30, 1.0],
        [0.10, -0.60, 0.0, 0.30, 1.0],
        [0.00, 0.00, 0.0, 0.30, 0.0],
        [-0.20, 0.10, 0.0, 0.30, 1.0],
    ]

    samples = [
        np.array(s, dtype=np.float32)
        for s in samples
    ]

    cursor = [0]

    def reset_fn():
        cursor[0] = 0

    def observation_fn():

        index = min(
            cursor[0],
            len(samples) - 1,
        )

        observation = samples[index].copy()

        cursor[0] += 1

        return observation

    def action_fn(action):
        # No physical servo commands in this test.
        pass

    # Existing 5-value environment
    base_env = CameraTrackingEnv(
        observation_fn=observation_fn,
        action_fn=action_fn,
        reset_fn=reset_fn,
        max_steps=10,
        max_lost_steps=4,
    )

    # New 7-value environment
    env = TargetMotionWrapper(base_env)

    print()
    print(
        "[OLD SPACE]",
        base_env.observation_space.shape,
    )

    print(
        "[NEW SPACE]",
        env.observation_space.shape,
    )

    assert env.observation_space.shape == (7,)

    # ------------------------------------------
    # RESET
    # ------------------------------------------

    obs, info = env.reset()

    print()
    print("[RESET]", obs)

    assert obs.shape == (7,)

    np.testing.assert_allclose(
        obs[5:],
        [0.0, 0.0],
        atol=1e-6,
    )

    assert env.observation_space.contains(obs)

    # ------------------------------------------
    # MOTION TEST
    # ------------------------------------------

    expected_motions = [
        [0.10, 0.15],
        [-0.20, -0.25],
        [0.00, 0.00],
        [0.00, 0.00],
    ]

    action = np.array(
        [0.0, 0.0],
        dtype=np.float32,
    )

    for step_number, expected in enumerate(
        expected_motions,
        start=1,
    ):

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        print(
            f"[STEP {step_number}] "
            f"ex={obs[0]:+.3f} "
            f"ey={obs[1]:+.3f} "
            f"dx={obs[5]:+.3f} "
            f"dy={obs[6]:+.3f} "
            f"visible={int(obs[4])}"
        )

        assert obs.shape == (7,)

        assert env.observation_space.contains(obs)

        np.testing.assert_allclose(
            obs[5:],
            expected,
            atol=1e-6,
        )

        assert not terminated
        assert not truncated

    # ------------------------------------------
    # EPISODE RESET TEST
    # ------------------------------------------

    obs, info = env.reset()

    print()
    print("[SECOND RESET]", obs)

    np.testing.assert_allclose(
        obs[5:],
        [0.0, 0.0],
        atol=1e-6,
    )

    env.close()

    print()
    print("[OK] 7-value observation space passed.")
    print("[OK] Motion updates passed.")
    print("[OK] Target-loss handling passed.")
    print("[OK] Episode motion reset passed.")
    print("[OK] Gymnasium motion wrapper test completed.")