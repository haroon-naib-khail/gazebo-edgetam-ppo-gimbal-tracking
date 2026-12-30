"""Step 14: verify Gymnasium reset homes the SG90 and returns live EdgeTAM data.

One manual target selection, one small test offset, two verified episode resets.
No PPO training; no changes to the original tracker, camera model, or villa.
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EdgeTAM_Tracking_Only"))

from track import (  # noqa: E402
    EdgeTAM, LatestFrame, Selection, display_frame,
    EDGE_REPO, CHECKPOINT, MODEL_CONFIG, PRECISION, COMPILE_MODEL,
    CPU_THREADS, KEEP_FRAMES, KEEP_HISTORY,
)
from observation.rl_observation import RLObservation  # noqa: E402
from control.servo_action import SG90ActionBridge  # noqa: E402
from environment.episode_reset import EpisodeReset, POSITION_TOLERANCE  # noqa: E402
from environment.camera_env import CameraTrackingEnv  # noqa: E402

WINDOW = "EdgeTAM | RL Episode Reset Test"
TEST_ACTION = np.array([0.5, -0.5], dtype=np.float32)


def format_obs(obs):
    return (
        f"ex={obs[0]:+.3f} ey={obs[1]:+.3f} "
        f"yaw={obs[2]:+.3f} pitch={obs[3]:+.3f} "
        f"visible={int(obs[4])}"
    )


class TrackingBridge:
    def __init__(self, backend, reader, observer, actuator, resetter):
        self.backend = backend
        self.reader = reader
        self.observer = observer
        self.actuator = actuator
        self.resetter = resetter
        self.sequence = 0
        self.box = None
        self.mask = None
        self.must_be_visible = False

    def reset_episode(self):
        """Home camera; require an image captured after home is reached."""
        self.resetter.reset_camera()
        # Drop any image received before the reset finished.
        with self.reader.condition:
            self.sequence = self.reader.sequence
        self.must_be_visible = True

    def observation(self):
        """Return live observation; only the reset phase waits for visibility."""
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            self.sequence, frame = self.reader.next(self.sequence, timeout=1.0)
            if frame is None:
                if self.reader.closed:
                    raise RuntimeError("Gazebo UDP video stream ended.")
                continue
            self.box, self.mask, *_ = self.backend.update(frame)
            obs = self.observer.get_observation(self.box)
            if obs is None:
                continue
            if self.must_be_visible and obs[4] < 0.5:
                continue
            self.must_be_visible = False
            return obs
        raise RuntimeError(
            "No visible target in a fresh post-reset frame. "
            "Select a target that stays visible near home, then retry."
        )

    def action(self, action):
        """Existing bounded SG90 action interface; no automatic policy."""
        self.actuator.apply_action(action)
        time.sleep(0.35)


def main():
    backend = EdgeTAM(
        EDGE_REPO, CHECKPOINT, model_config=MODEL_CONFIG,
        precision=PRECISION, compile_model=COMPILE_MODEL,
        cpu_threads=CPU_THREADS, keep_frames=KEEP_FRAMES,
        keep_history=KEEP_HISTORY, state_device="cuda",
        video_storage_device="cuda", preprocess_device="cuda",
    )
    reader = LatestFrame()
    selection = Selection()
    observer = RLObservation()
    actuator = SG90ActionBridge()
    resetter = EpisodeReset(servo_bridge=actuator)
    bridge = TrackingBridge(backend, reader, observer, actuator, resetter)

    env = CameraTrackingEnv(
        observation_fn=bridge.observation,
        action_fn=bridge.action,
        reset_fn=bridge.reset_episode,
        max_steps=200,
        max_lost_steps=10,
    )

    selected = False
    initial_angles = None
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, selection.on_mouse)
    print("[READY] Click a target, wait for its box, then press T once.")
    print("[INFO] Two real env.reset() calls; no PPO training.")

    try:
        while True:
            bridge.sequence, frame = reader.next(bridge.sequence, timeout=1.0)
            if frame is None:
                if reader.closed:
                    raise RuntimeError("Gazebo video stream ended.")
                if cv2.waitKey(1) & 0xff in (ord("q"), 27):
                    break
                continue

            if selected:
                bridge.box, bridge.mask, *_ = backend.update(frame)

            selection.shown_frame = frame
            cv2.imshow(WINDOW, display_frame(frame, bridge.box, bridge.mask))
            key = cv2.waitKey(1) & 0xff

            if key in (ord("q"), 27):
                break
            if key == ord("r") or selection.reset:
                selection.reset = False
                selection.click = None
                backend.reset()
                selected = False
                bridge.box = bridge.mask = None
                print("[TRACK] Reset")
                continue

            clicked = selection.take_click()
            if clicked is not None:
                clicked_frame, point = clicked
                if selected:
                    backend.reset()
                bridge.box, bridge.mask, *_ = backend.start(clicked_frame, point=point)
                selected = True
                print(f"[TRACK] Selected point {point}")

            if key != ord("t"):
                continue
            if not selected or bridge.box is None:
                print("[SKIP] Select a visible target first.")
                continue
            current = observer.get_observation(bridge.box)
            if current is None or current[4] < 0.5:
                print("[SKIP] Target or joint observation unavailable.")
                continue

            initial_angles = actuator.wait_until_ready()
            print("[BEFORE]", format_obs(current))

            # Small test offset: +0.05 rad yaw / -0.05 rad pitch.
            targets = actuator.apply_action(TEST_ACTION)
            time.sleep(0.6)
            moved_angles = actuator.get_angles()
            if moved_angles is None:
                raise RuntimeError("Joint feedback unavailable after test movement.")
            print(
                f"[OFFSET] command=({targets[0]:+.3f}, {targets[1]:+.3f}) "
                f"actual=({moved_angles[0]:+.3f}, {moved_angles[1]:+.3f})"
            )

            # First reset homes the servos AND obtains a fresh visible frame.
            obs1, _ = env.reset()
            print("[EPISODE 1 READY]", format_obs(obs1))
            assert abs(obs1[2]) <= POSITION_TOLERANCE
            assert abs(obs1[3]) <= POSITION_TOLERANCE
            assert obs1[4] >= 0.5

            # Second reset must also work without another target click.
            obs2, _ = env.reset()
            print("[EPISODE 2 READY]", format_obs(obs2))
            assert abs(obs2[2]) <= POSITION_TOLERANCE
            assert abs(obs2[3]) <= POSITION_TOLERANCE
            assert obs2[4] >= 0.5
            print("[OK] Two live episode resets returned visible observations at home.")
            break
    finally:
        if initial_angles is not None:
            actuator.set_position(*initial_angles)
            print("[RESTORE] Original camera angles commanded.")
        env.close()
        reader.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
