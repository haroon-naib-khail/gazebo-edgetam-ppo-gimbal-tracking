"""Step 17: Test multiple live Gymnasium steps.

Uses automatic yellow-balloon selection and EdgeTAM.
No PPO training.
"""

import sys
import os
import math
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "EdgeTAM_Tracking_Only"))

from track import (
    EdgeTAM, LatestFrame,
    EDGE_REPO, CHECKPOINT, MODEL_CONFIG, PRECISION,
    COMPILE_MODEL, CPU_THREADS, KEEP_FRAMES, KEEP_HISTORY,
)

from tracking.target_detection import TARGET_COLOR
from tracking.reset_helpers import format_obs
from tracking.tracker_bridge import AutoTrackingBridge, WINDOW

from observation.rl_observation import RLObservation
from control.servo_action import SG90ActionBridge
from environment.episode_reset import EpisodeReset
from environment.camera_env import CameraTrackingEnv


# Small test actions.
# These are predetermined, NOT produced by PPO.
ACTIONS = [
    np.array([+0.25,  0.00], dtype=np.float32),
    np.array([ 0.00, +0.25], dtype=np.float32),
    np.array([-0.25,  0.00], dtype=np.float32),
    np.array([ 0.00, -0.25], dtype=np.float32),
    np.array([+0.25, -0.25], dtype=np.float32),
    np.array([-0.25, +0.25], dtype=np.float32),
]


# Step 61: default to the validated zero-delay configuration.
# Set CAMERA_RL_SETTLE_MS=400 to reproduce the original timing.
SETTLE_MS = float(os.environ.get("CAMERA_RL_SETTLE_MS", "0"))
if not math.isfinite(SETTLE_MS) or not 0 <= SETTLE_MS <= 400:
    raise ValueError("CAMERA_RL_SETTLE_MS must be between 0 and 400")


class FreshFrameBridge(AutoTrackingBridge):

    def action(self, action):
        """Publish the command and require a newer received video frame.

        A newer receiver sequence is not proof of actuator settling or
        a post-command sensor exposure; it preserves the existing barrier.
        """
        self.actuator.apply_action(action)

        if SETTLE_MS > 0:
            time.sleep(SETTLE_MS / 1000.0)

        with self.reader.condition:
            self.sequence = self.reader.sequence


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

    bridge = FreshFrameBridge(
        backend,
        reader,
        observer,
        actuator,
        resetter,
    )

    env = CameraTrackingEnv(
        observation_fn=bridge.observation,
        action_fn=bridge.action,
        reset_fn=bridge.reset_episode,
        max_steps=len(ACTIONS),
        max_lost_steps=4,
    )

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_AUTOSIZE
    )

    print(
        f"[READY] Two live episodes; target={TARGET_COLOR}"
    )

    print(
        "[INFO] Predetermined actions only. No PPO training."
    )

    try:

        for episode in (1, 2):

            # Reset camera and automatically select balloon.
            obs, _ = env.reset()

            print(
                f"[EPISODE {episode} START] "
                f"{format_obs(obs)}"
            )

            total_reward = 0.0
            completed = False

            for index, action in enumerate(
                ACTIONS,
                start=1,
            ):

                # REAL GYMNASIUM STEP
                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward

                print(
                    f"[STEP {episode}.{index}] "
                    f"action=({action[0]:+.2f},"
                    f"{action[1]:+.2f}) "
                    f"{format_obs(obs)} "
                    f"reward={reward:+.3f} "
                    f"applied={info['action_applied']} "
                    f"lost={info['lost_steps']} "
                    f"terminated={terminated} "
                    f"truncated={truncated}"
                )

                if terminated or truncated:

                    completed = True

                    reason = (
                        "target lost"
                        if terminated
                        else "step limit"
                    )

                    print(
                        f"[EPISODE {episode} END] "
                        f"reason={reason} "
                        f"steps={index} "
                        f"total_reward={total_reward:+.3f}"
                    )

                    break

            if not completed:
                raise RuntimeError(
                    "Episode did not finish as expected."
                )

        print(
            "[OK] Two live multi-step episodes completed."
        )

    finally:

        try:
            # Physically verify camera returns home.
            resetter.reset_camera()

        except Exception as error:
            print(
                f"[CLEANUP WARNING] "
                f"Camera reset not verified: {error}"
            )

        finally:
            env.close()
            reader.close()
            cv2.destroyAllWindows()

            print("[CLEANUP] Video receiver closed.")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print("[STOPPED] User exited.")