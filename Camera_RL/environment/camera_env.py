import gymnasium as gym
import numpy as np
from environment.reward import calculate_reward
from environment.rl_spaces import observation_space, action_space


class CameraTrackingEnv(gym.Env):
    """
    Reinforcement-learning environment for SG90 camera tracking.

    Observation:
        [error_x, error_y, yaw, pitch, visible]

    Action:
        [yaw_action, pitch_action]

    The observation and action functions are provided externally.
    This class does not directly control Gazebo.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        observation_fn,
        action_fn,
        reset_fn=None,
        max_steps=200,
        max_lost_steps=10,
    ):
        super().__init__()

        self.observation_space = observation_space
        self.action_space = action_space

        self.observation_fn = observation_fn
        self.action_fn = action_fn
        self.reset_fn = reset_fn

        self.max_steps = max_steps
        self.max_lost_steps = max_lost_steps

        self.step_count = 0
        self.lost_steps = 0
        self.episode_active = False
        self.last_observation = None

    def _get_observation(self):
        obs = self.observation_fn()

        if obs is None:
            raise RuntimeError("Observation is not available.")

        obs = np.asarray(obs, dtype=np.float32)

        if not self.observation_space.contains(obs):
            raise ValueError(f"Invalid observation: {obs}")

        return obs.copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.episode_active = False
        self.last_observation = None

        self.step_count = 0
        self.lost_steps = 0

        if self.reset_fn is not None:
            self.reset_fn()

        observation = self._get_observation()

        if observation[4] < 0.5:
            raise RuntimeError(
                "Cannot start episode: target is not visible. "
                "Select or reacquire a target first."
            )

        self.last_observation = observation.copy()
        self.episode_active = True

        return observation, {}

    def step(self, action):
        if not self.episode_active:
            raise RuntimeError(
                "Episode is not active. Call reset() first."
            )

        action = np.asarray(action, dtype=np.float32)

        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action}")

        # Do not issue movement commands when tracking is lost.
        action_applied = (
            self.last_observation is not None
            and self.last_observation[4] >= 0.5
        )

        if action_applied:
            self.action_fn(action.copy())

        # The observation callback must provide a fresh frame.
        observation = self._get_observation()

        self.last_observation = observation.copy()

        error_x = float(observation[0])
        error_y = float(observation[1])
        visible = observation[4] >= 0.5

        # -----------------------------------------
        # TARGET VISIBILITY AND LOSS COUNTER
        # -----------------------------------------

        if visible:
            self.lost_steps = 0

            distance = float(
                np.hypot(error_x, error_y) / np.sqrt(2.0)
            )

        else:
            self.lost_steps += 1
            distance = None


        # -----------------------------------------
        # NEW REWARD FUNCTION
        # -----------------------------------------

        reward = calculate_reward(
            observation,
            action=action if action_applied else None,
        )

        self.step_count += 1

        terminated = self.lost_steps >= self.max_lost_steps
        truncated = self.step_count >= self.max_steps

        if terminated or truncated:
            self.episode_active = False

        info = {
            "target_visible": bool(visible),
            "target_distance": (
                float(distance) if distance is not None else None
            ),
            "lost_steps": self.lost_steps,
            "step_count": self.step_count,
            "action_applied": bool(action_applied),
        }

        return (
            observation,
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )


# ----------------------------------------------------
# OFFLINE TEST
# These observations are predefined test data.
# No Gazebo or servo commands are used.
# ----------------------------------------------------

if __name__ == "__main__":

    class MockBridge:
        def __init__(self):
            self.observations = [
                [0.80, -0.60, 0.0, 0.0, 1.0],
                [0.40, -0.30, 0.0, 0.0, 1.0],
                [0.10, -0.10, 0.0, 0.0, 1.0],
                [0.00,  0.00, 0.0, 0.0, 0.0],
                [0.00,  0.00, 0.0, 0.0, 0.0],
            ]
            self.index = 0

        def reset(self):
            self.index = 0

        def observe(self):
            index = min(self.index, len(self.observations) - 1)
            obs = self.observations[index]
            self.index += 1
            return np.array(obs, dtype=np.float32)

        def apply_action(self, action):
            # Dummy actuator: deliberately does nothing.
            pass

    mock = MockBridge()

    env = CameraTrackingEnv(
        observation_fn=mock.observe,
        action_fn=mock.apply_action,
        reset_fn=mock.reset,
        max_steps=10,
        max_lost_steps=2,
    )

    obs, info = env.reset()

    print("[RESET] Observation:", obs)

    for step in range(10):
        action = np.array([0.0, 0.0], dtype=np.float32)

        obs, reward, terminated, truncated, info = env.step(action)

        print(
            f"[STEP {step + 1}] "
            f"reward={reward:+.3f} | "
            f"visible={int(obs[4])} | "
            f"terminated={terminated} | "
            f"truncated={truncated}"
        )

        if terminated or truncated:
            print("[EPISODE FINISHED]")
            break

    env.close()

    # Validate the Gymnasium API using the mock bridge.
    from stable_baselines3.common.env_checker import check_env

    check_mock = MockBridge()

    check_environment = CameraTrackingEnv(
        observation_fn=check_mock.observe,
        action_fn=check_mock.apply_action,
        reset_fn=check_mock.reset,
        max_steps=10,
        max_lost_steps=2,
    )

    check_env(check_environment, warn=True)
    check_environment.close()

    print("[OK] Gymnasium environment validation passed.")