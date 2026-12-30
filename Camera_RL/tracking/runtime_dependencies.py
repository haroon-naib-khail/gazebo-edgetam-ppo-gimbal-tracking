"""Step 19: Evaluate the saved PPO model."""

import sys
from pathlib import Path

import cv2
import numpy as np
from stable_baselines3 import PPO
from observation.motion_wrapper import TargetMotionWrapper
import os

PD_KD = float(os.environ.get("PD_KD", "0.08"))
ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "EdgeTAM_Tracking_Only")
)

from track import (
    EdgeTAM,
    LatestFrame,
    EDGE_REPO,
    CHECKPOINT,
    MODEL_CONFIG,
    PRECISION,
    COMPILE_MODEL,
    CPU_THREADS,
    KEEP_FRAMES,
    KEEP_HISTORY,
)

from tracking.fresh_frame_bridge import FreshFrameBridge
from tracking.tracker_bridge import WINDOW
from tracking.target_detection import TARGET_COLOR

from observation.rl_observation import RLObservation
from control.servo_action import SG90ActionBridge
from environment.episode_reset import EpisodeReset
from environment.camera_env import CameraTrackingEnv


MODEL_PATH = (
    ROOT
    / "Camera_RL"
    / "models"
    / "legacy_v9"
    / "ppo_sg90_yellow_motion_v9_pd.zip"
)

EPISODES = 2
MAX_STEPS = 20


def main():

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"PPO model not found: {MODEL_PATH}"
        )

    # Load the saved policy.
    model = PPO.load(
        str(MODEL_PATH),
        device="cpu"
    )


    print(f"[MODEL] Loaded: {MODEL_PATH}")
    print(f"[TARGET] {TARGET_COLOR} balloon")
    print(f"[MODE] Direct PD evaluation: KP=0.12, KD={PD_KD:.2f}")
    print("[INFO] PPO model loaded for compatibility only; actions come from PD")
    print("[INFO] No training or model updates")

    reader = None
    resetter = None
    env = None

    try:

        # Load EdgeTAM.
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

        # Existing working components.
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
            max_steps=MAX_STEPS,
            max_lost_steps=4,
        )

        # Extend observations from 5 values to 7
        env = TargetMotionWrapper(env)

        print("[RL] Observation space:", env.observation_space.shape)
        print("[MODEL] Observation space:", model.observation_space.shape)

        assert env.observation_space.shape == (7,)
        assert model.observation_space.shape == (7,)

        print("[OK] Motion-aware PPO evaluation ready.")

        cv2.namedWindow(
            WINDOW,
            cv2.WINDOW_AUTOSIZE
        )

        # Evaluate two episodes.
        for episode in range(1, EPISODES + 1):

            obs, info = env.reset()

            total_reward = 0.0
            visible_steps = 0
            steps = 0

            print(
                f"\n[EPISODE {episode} START] "
                f"observation={obs}"
            )

            for step in range(1, MAX_STEPS + 1):

                # The trained PPO model chooses the action.
                # ==========================================
                # STEP 55: DIRECT MOTION-AWARE PD CONTROLLER
                # ==========================================

                KP = 0.12
                KD = PD_KD
                MAX_ACTION = 0.15

                observation = np.asarray(
                    obs,
                    dtype=np.float32,
                )

                # Observation:
                # [ex, ey, yaw, pitch, visible, delta_ex, delta_ey]

                if observation[4] >= 0.5:

                    proportional = KP * observation[0:2]

                    derivative = KD * observation[5:7]

                    action = np.clip(
                        proportional + derivative,
                        -MAX_ACTION,
                        MAX_ACTION,
                    ).astype(np.float32)

                else:

                    proportional = np.zeros(2, dtype=np.float32)
                    derivative = np.zeros(2, dtype=np.float32)
                    action = np.zeros(2, dtype=np.float32)

                print(
                    f"[PD KD={KD:.2f}] "
                    f"P=({proportional[0]:+.4f},{proportional[1]:+.4f}) "
                    f"D=({derivative[0]:+.4f},{derivative[1]:+.4f}) "
                    f"action=({action[0]:+.4f},{action[1]:+.4f})"
                )

                action = np.asarray(
                    action,
                    dtype=np.float32
                )

                # Execute the action in live Gazebo.
                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )

                total_reward += reward
                visible_steps += int(obs[4] >= 0.5)
                steps = step

                print(
                    f"[EVAL {episode}.{step}] "
                    f"action=({action[0]:+.2f},"
                    f"{action[1]:+.2f}) "
                    f"ex={obs[0]:+.3f} "
                    f"ey={obs[1]:+.3f} "
                    f"yaw={obs[2]:+.3f} "
                    f"pitch={obs[3]:+.3f} "
                    f"visible={int(obs[4])} "
                    f"reward={reward:+.3f} "
                    f"applied={info['action_applied']}"
                )

                if terminated or truncated:

                    reason = (
                        "target lost"
                        if terminated
                        else "step limit"
                    )

                    print(
                        f"[EPISODE {episode} END] "
                        f"reason={reason}"
                    )

                    break

            print(
                f"[EPISODE {episode} SUMMARY] "
                f"steps={steps} "
                f"total_reward={total_reward:+.3f} "
                f"visible={visible_steps}/{steps}"
            )

        print(
            "\n[OK] PPO evaluation completed."
        )

    finally:

        if resetter is not None:
            try:
                resetter.reset_camera()
            except Exception as error:
                print(
                    f"[WARNING] Camera reset "
                    f"not verified: {error}"
                )

        if env is not None:
            env.close()

        if reader is not None:
            reader.close()

        cv2.destroyAllWindows()

        print("[CLEANUP] Evaluation finished.")


if __name__ == "__main__":
    main()