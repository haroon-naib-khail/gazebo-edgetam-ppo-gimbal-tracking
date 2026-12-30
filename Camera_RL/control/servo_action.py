import os
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import time
import numpy as np

from gz.transport13 import Node
from gz.msgs10.double_pb2 import Double

from observation.joint_observation import JointObserver
from environment.rl_spaces import YAW_LIMIT, PITCH_LIMIT


YAW_TOPIC = "/camera_gimbal/yaw_cmd"
PITCH_TOPIC = "/camera_gimbal/pitch_cmd"

MAX_ANGLE_STEP = 0.1

# Step 60: image-space positive actions mean right and down.
# The reported Gazebo joint directions are reversed on both axes.
# Only relative RL commands are mapped; absolute positions remain unchanged.
YAW_ACTION_SIGN = -1.0
PITCH_ACTION_SIGN = -1.0


class SG90ActionBridge:
    """
    Converts normalized RL actions into Gazebo
    yaw and pitch position commands.
    """

    def __init__(self):
        self.joints = JointObserver()

        self.node = Node()

        self.yaw_pub = self.node.advertise(
            YAW_TOPIC, Double
        )

        self.pitch_pub = self.node.advertise(
            PITCH_TOPIC, Double
        )

    def get_angles(self):
        yaw, pitch, yaw_ok, pitch_ok = (
            self.joints.get_angles()
        )

        if (
            yaw is None
            or pitch is None
            or not yaw_ok
            or not pitch_ok
        ):
            return None

        return float(yaw), float(pitch)

    def wait_until_ready(self, timeout=5.0):
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            angles = self.get_angles()

            if angles is not None:
                return angles

            time.sleep(0.05)

        raise RuntimeError(
            "Gazebo joint feedback is unavailable."
        )

    def set_position(self, yaw, pitch):
        """
        Send bounded absolute position commands.
        """

        yaw = float(np.clip(
            yaw, -YAW_LIMIT, YAW_LIMIT
        ))

        pitch = float(np.clip(
            pitch, -PITCH_LIMIT, PITCH_LIMIT
        ))

        yaw_msg = Double()
        yaw_msg.data = yaw

        pitch_msg = Double()
        pitch_msg.data = pitch

        self.yaw_pub.publish(yaw_msg)
        self.pitch_pub.publish(pitch_msg)

        return yaw, pitch

    def apply_action(self, action):
        """
        RL action: [yaw_action, pitch_action]

        Positive yaw means right; positive pitch means down.
        Each action value must be within [-1, 1].
        """

        action = np.asarray(
            action, dtype=np.float32
        )

        if (
            action.shape != (2,)
            or not np.all(np.isfinite(action))
            or np.any(np.abs(action) > 1.0)
        ):
            raise ValueError(
                "Action must contain two finite "
                "values between -1 and 1."
            )

        angles = self.get_angles()

        if angles is None:
            raise RuntimeError(
                "Joint feedback is not available."
            )

        current_yaw, current_pitch = angles

        target_yaw = (
            current_yaw
            + YAW_ACTION_SIGN * float(action[0]) * MAX_ANGLE_STEP
        )

        target_pitch = (
            current_pitch
            + PITCH_ACTION_SIGN * float(action[1]) * MAX_ANGLE_STEP
        )

        return self.set_position(
            target_yaw, target_pitch
        )


if __name__ == "__main__":

    bridge = SG90ActionBridge()

    initial_yaw, initial_pitch = (
        bridge.wait_until_ready()
    )

    print(
        f"[INITIAL] yaw={initial_yaw:+.4f} | "
        f"pitch={initial_pitch:+.4f}"
    )

    try:
        # Small test movement only
        action = np.array(
            [1.0, -1.0],
            dtype=np.float32
        )

        target_yaw, target_pitch = (
            bridge.apply_action(action)
        )

        print(
            f"[COMMAND] yaw={target_yaw:+.4f} | "
            f"pitch={target_pitch:+.4f}"
        )

        time.sleep(0.75)

        angles = bridge.get_angles()

        if angles is not None:
            yaw, pitch = angles

            print(
                f"[FEEDBACK] yaw={yaw:+.4f} | "
                f"pitch={pitch:+.4f}"
            )

    finally:
        # Restore the initial camera position
        bridge.set_position(
            initial_yaw, initial_pitch
        )

        print("[RESET] Restoring initial angles")

        time.sleep(0.75)

        angles = bridge.get_angles()

        if angles is not None:
            print(
                f"[FINAL] yaw={angles[0]:+.4f} | "
                f"pitch={angles[1]:+.4f}"
            )