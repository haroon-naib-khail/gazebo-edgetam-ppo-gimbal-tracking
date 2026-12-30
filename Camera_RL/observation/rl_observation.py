import time
import numpy as np

from observation.joint_observation import JointObserver
from observation.target_observation import get_target_observation


class RLObservation:
    """
    Combines EdgeTAM tracking information with
    actual Gazebo yaw/pitch joint positions.

    Read-only: does not control the camera.
    """

    def __init__(self):
        self.joints = JointObserver()

    def get_observation(self, box):
        """
        Args:
            box: EdgeTAM bounding box (x, y, width, height)
                 or None if the target is lost.

        Returns:
            numpy array:
            [error_x, error_y, yaw, pitch, visible]

            Returns None while waiting for valid joint feedback.
        """

        # Read EdgeTAM target information
        target_obs = get_target_observation(box)

        # Read actual SG90 joint angles
        yaw, pitch, yaw_available, pitch_available = (
            self.joints.get_angles()
        )

        # Wait until both joint states are available
        if (
            yaw is None
            or pitch is None
            or not yaw_available
            or not pitch_available
        ):
            return None

        observation = np.array(
            [
                target_obs[0],  # Horizontal tracking error
                target_obs[1],  # Vertical tracking error
                yaw,            # Actual yaw angle (radians)
                pitch,          # Actual pitch angle (radians)
                target_obs[2],  # Target visibility
            ],
            dtype=np.float32,
        )

        return observation


if __name__ == "__main__":

    observer = RLObservation()

    # Example EdgeTAM bounding box
    # Used only to test the observation combination
    test_box = (600, 80, 40, 40)

    print("[INFO] Testing combined RL observations")
    print("[INFO] Bounding box is simulated for this test")
    print("[INFO] Joint angles come from live Gazebo")
    print("[INFO] No camera commands will be sent")

    for _ in range(10):

        obs = observer.get_observation(test_box)

        if obs is None:
            print("[WAITING] Gazebo joint feedback")
        else:
            print(
                f"[RL OBS] "
                f"error_x={obs[0]:+.3f} | "
                f"error_y={obs[1]:+.3f} | "
                f"yaw={obs[2]:+.3f} | "
                f"pitch={obs[3]:+.3f} | "
                f"visible={int(obs[4])}"
            )

        time.sleep(0.5)