import time

from control.servo_action import SG90ActionBridge
from environment.rl_spaces import YAW_LIMIT, PITCH_LIMIT


INITIAL_YAW = 0.0
INITIAL_PITCH = 0.30

POSITION_TOLERANCE = 0.02
RESET_TIMEOUT = 5.0
SETTLE_TIME = 0.2


class EpisodeReset:
    """
    Reset the SG90 camera to its initial position.

    Verifies the actual yaw and pitch angles
    before reporting that the reset succeeded.
    """

    def __init__(self, servo_bridge=None):
        self.servo = (
            servo_bridge
            if servo_bridge is not None
            else SG90ActionBridge()
        )

    def reset_camera(self):

        # Make sure joint feedback is available.
        self.servo.wait_until_ready(timeout=5.0)

        print("[RESET] Moving camera to initial position")

        # Command both joints to their home positions.
        self.servo.set_position(
            INITIAL_YAW,
            INITIAL_PITCH,
        )

        deadline = time.monotonic() + RESET_TIMEOUT
        stable_since = None

        while time.monotonic() < deadline:

            angles = self.servo.get_angles()

            if angles is None:
                stable_since = None
                time.sleep(0.05)
                continue

            yaw, pitch = angles

            yaw_error = abs(yaw - INITIAL_YAW)
            pitch_error = abs(pitch - INITIAL_PITCH)

            within_tolerance = (
                yaw_error <= POSITION_TOLERANCE
                and pitch_error <= POSITION_TOLERANCE
            )

            if within_tolerance:

                if stable_since is None:
                    stable_since = time.monotonic()

                # Both joints must remain near home
                # for a short settling period.
                if (
                    time.monotonic() - stable_since
                    >= SETTLE_TIME
                ):

                    print(
                        f"[RESET OK] "
                        f"yaw={yaw:+.4f} "
                        f"pitch={pitch:+.4f}"
                    )

                    return yaw, pitch

            else:
                stable_since = None

            time.sleep(0.05)

        raise TimeoutError(
            "Camera did not reach its initial "
            "position within the timeout."
        )


# --------------------------------------------------
# TEST: MOVE CAMERA SLIGHTLY, THEN RESET IT
# --------------------------------------------------

if __name__ == "__main__":

    reset_controller = EpisodeReset()
    servo = reset_controller.servo

    initial_yaw, initial_pitch = (
        servo.wait_until_ready()
    )

    print(
        f"[INITIAL] "
        f"yaw={initial_yaw:+.4f} "
        f"pitch={initial_pitch:+.4f}"
    )

    try:
        # Move the camera slightly away from its
        # current position for this test.
        test_yaw = max(
            -YAW_LIMIT,
            min(YAW_LIMIT, initial_yaw + 0.1),
        )

        test_pitch = max(
            -PITCH_LIMIT,
            min(PITCH_LIMIT, initial_pitch - 0.1),
        )

        servo.set_position(
            test_yaw,
            test_pitch,
        )

        time.sleep(0.7)

        moved_angles = servo.get_angles()

        if moved_angles is None:
            raise RuntimeError(
                "Joint feedback unavailable during test."
            )

        print(
            f"[TEST MOVEMENT] "
            f"yaw={moved_angles[0]:+.4f} "
            f"pitch={moved_angles[1]:+.4f}"
        )

        # Reset camera to home.
        final_yaw, final_pitch = (
            reset_controller.reset_camera()
        )

        assert abs(final_yaw - INITIAL_YAW) <= POSITION_TOLERANCE
        assert abs(final_pitch - INITIAL_PITCH) <= POSITION_TOLERANCE

        print("[OK] Camera episode reset passed.")

    finally:
        # Restore the camera position it had before
        # this test, even if the test raises an error.
        servo.set_position(
            initial_yaw,
            initial_pitch,
        )

        print("[RESTORE] Original camera angles commanded.")