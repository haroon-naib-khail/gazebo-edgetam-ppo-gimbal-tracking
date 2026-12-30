import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "EdgeTAM_Tracking_Only")
)

from track import (
    EdgeTAM,
    LatestFrame,
    display_frame,
    EDGE_REPO,
    CHECKPOINT,
    MODEL_CONFIG,
    PRECISION,
    COMPILE_MODEL,
    CPU_THREADS,
    KEEP_FRAMES,
    KEEP_HISTORY,
)

from tracking.target_detection import (
    find_target_balloon,
    TARGET_COLOR,
)

from tracking.reset_helpers import (
    TrackingBridge,
    format_obs,
)

from observation.rl_observation import RLObservation
from control.servo_action import SG90ActionBridge
from environment.episode_reset import (
    EpisodeReset,
    POSITION_TOLERANCE,
    INITIAL_YAW,
    INITIAL_PITCH,
)
from environment.camera_env import CameraTrackingEnv


WINDOW = "RL | Automatic Episode Reset"


class AutoTrackingBridge(TrackingBridge):

    def _display(self, frame, box=None, mask=None):

        view = display_frame(frame, box, mask)

        cv2.rectangle(
            view,
            (0, 0),
            (768, 34),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            view,
            f"Auto target: {TARGET_COLOR} | Q: quit",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 255),
            2
        )

        cv2.imshow(WINDOW, view)

        if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
            raise KeyboardInterrupt

    def reset_episode(self):

        # Return SG90 camera to home.
        self.resetter.reset_camera()

        # Remove the previous EdgeTAM target.
        self.backend.reset()

        self.box = None
        self.mask = None

        self.must_be_visible = True

        # Ignore frames captured before reset.
        with self.reader.condition:
            self.sequence = self.reader.sequence

        previous = None
        streak = 0

        deadline = time.monotonic() + 25.0

        print(
            f"[SEARCH] Looking for {TARGET_COLOR} balloon "
            "after camera reset"
        )

        while time.monotonic() < deadline:

            self.sequence, frame = self.reader.next(
                self.sequence,
                timeout=1.0
            )

            if frame is None:

                if self.reader.closed:
                    raise RuntimeError(
                        "Gazebo camera stream ended"
                    )

                cv2.waitKey(1)
                continue

            if frame.shape[:2] != (432, 768):
                raise RuntimeError(
                    f"Unexpected image size: {frame.shape}"
                )

            # Reuse the working yellow-balloon detector.
            point = find_target_balloon(frame)

            self._display(frame)

            if point is None:
                previous = None
                streak = 0
                continue

            # Require three consecutive nearby detections.
            if (
                previous is not None
                and np.hypot(
                    point[0] - previous[0],
                    point[1] - previous[1]
                ) < 30
            ):
                streak += 1
            else:
                streak = 1

            previous = point

            if streak >= 3:

                self.box, self.mask, *_ = (
                    self.backend.start(
                        frame,
                        point=point
                    )
                )

                print(
                    f"[AUTO SELECT] "
                    f"{TARGET_COLOR} balloon at {point}"
                )

                return

        raise RuntimeError(
            f"Could not find a suitable {TARGET_COLOR} "
            "target within 25 seconds"
        )

    def observation(self):

        # Obtain fresh EdgeTAM observations.
        deadline = time.monotonic() + 12.0

        while time.monotonic() < deadline:

            self.sequence, frame = self.reader.next(
                self.sequence,
                timeout=1.0
            )

            if frame is None:

                if self.reader.closed:
                    raise RuntimeError(
                        "Gazebo camera stream ended"
                    )

                cv2.waitKey(1)
                continue

            self.box, self.mask, *_ = (
                self.backend.update(frame)
            )

            self._display(
                frame,
                self.box,
                self.mask
            )

            observation = (
                self.observer.get_observation(
                    self.box
                )
            )

            if observation is None:
                continue

            if (
                self.must_be_visible
                and observation[4] < 0.5
            ):
                continue

            self.must_be_visible = False

            return observation

        raise RuntimeError(
            "EdgeTAM did not provide a visible "
            "fresh target in 12 seconds"
        )


def main():

    backend = EdgeTAM(
        EDGE_REPO,
        CHECKPOINT,
        model_config=MODEL_CONFIG,
        precision=PRECISION,
        compile_model=COMPILE_MODEL,
        cpu_threads=CPU_THREADS,
        keep_frames=KEEP_FRAMES,
        keep_history=KEEP_HISTORY,
        state_device="cuda",
        video_storage_device="cuda",
        preprocess_device="cuda",
    )

    reader = LatestFrame()

    observer = RLObservation()

    actuator = SG90ActionBridge()

    resetter = EpisodeReset(
        servo_bridge=actuator
    )

    bridge = AutoTrackingBridge(
        backend,
        reader,
        observer,
        actuator,
        resetter
    )

    env = CameraTrackingEnv(
        observation_fn=bridge.observation,
        action_fn=bridge.action,
        reset_fn=bridge.reset_episode,
        max_steps=200,
        max_lost_steps=10,
    )

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_AUTOSIZE
    )

    print(
        f"[READY] Two automatic Gymnasium resets, "
        f"target={TARGET_COLOR}"
    )

    print(
        "[INFO] No clicks, no PPO, no RL actions."
    )

    try:

        for episode in (1, 2):

            # Real Gymnasium reset.
            obs, _ = env.reset()

            # Verify target visibility.
            assert obs[4] >= 0.5, (
                "Target not visible"
            )

            # Verify physical joint positions.
            assert abs(obs[2] - INITIAL_YAW) <= POSITION_TOLERANCE
            assert abs(obs[3] - INITIAL_PITCH) <= POSITION_TOLERANCE

            print(
                f"[EPISODE {episode} READY] "
                f"{format_obs(obs)}"
            )

            time.sleep(0.3)

        print(
            "[OK] Two automatic episode resets "
            "succeeded without clicking."
        )

    finally:

        try:
            actuator.set_position(INITIAL_YAW, INITIAL_PITCH)

        finally:
            env.close()
            reader.close()
            cv2.destroyAllWindows()

            print(
                "[CLEANUP] Camera commanded home; "
                "receiver closed"
            )


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("[STOPPED] User exited")