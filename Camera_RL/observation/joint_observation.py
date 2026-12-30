import os

# Required for Gazebo protobuf compatibility
os.environ["PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION"] = "python"

import time
from threading import Lock

from gz.transport13 import Node
from gz.msgs10.model_pb2 import Model


TOPIC = "/world/gimbal_world/model/camera_gimbal/joint_state"


class JointObserver:
    def __init__(self):
        self.node = Node()
        self.lock = Lock()

        self.yaw = None
        self.pitch = None

        self.yaw_field_present = False
        self.pitch_field_present = False

        success = self.node.subscribe(
            Model,
            TOPIC,
            self.callback
        )

        if not success:
            raise RuntimeError("Could not subscribe to joint states")

        print("[CONNECTED]", TOPIC)

    def callback(self, msg):
        with self.lock:
            for joint in msg.joint:

                if joint.name == "yaw_joint":
                    self.yaw = joint.axis1.position
                    self.yaw_field_present = joint.HasField("axis1")

                elif joint.name == "pitch_joint":
                    self.pitch = joint.axis1.position
                    self.pitch_field_present = joint.HasField("axis1")

    def get_angles(self):
        with self.lock:
            return (
                self.yaw,
                self.pitch,
                self.yaw_field_present,
                self.pitch_field_present,
            )


def main():
    observer = JointObserver()

    print("[INFO] Reading SG90 joint positions")
    print("[INFO] Read-only mode: no servo commands")
    print("[INFO] Press Ctrl+C to exit")

    try:
        while True:
            yaw, pitch, yaw_present, pitch_present = observer.get_angles()

            if yaw is None or pitch is None:
                print("[WAITING] Joint data not received yet")
            else:
                print(
                    f"[JOINT OBS] "
                    f"yaw={yaw:+.4f} rad | "
                    f"pitch={pitch:+.4f} rad | "
                    f"axis_available=({yaw_present}, {pitch_present})"
                )

            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[STOPPED] Joint observer closed")


if __name__ == "__main__":
    main()