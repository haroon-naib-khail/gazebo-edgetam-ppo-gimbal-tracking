#!/usr/bin/env python3
"""Step 64: evaluate the cloned V10 actor in the validated Gazebo balloon scene.
The reusable live environment uses Step 62 motion semantics. No learning or model writes.
"""
import argparse
import json
import math
import time
from pathlib import Path
from contextlib import contextmanager
import numpy as np
from evaluation.evaluate_pd import TimedMotionObserver
from evaluation.pd_diagnostics import summarize, save_csv

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / 'models/behavioral_cloning/20261210_093324_880104/ppo_sg90_yellow_motion_v10_bc.zip'


from tracking.frame_reader import make_timestamped_reader


def make_motion_wrapper(gym):
    class V10MotionWrapper(gym.Wrapper):
        def __init__(self, env, reader, bridge):
            super().__init__(env)
            self.reader, self.bridge = reader, bridge
            self.motion = TimedMotionObserver(reference_s=.06)
            self.observation_space = gym.spaces.Box(
                np.r_[env.observation_space.low, [-1., -1.]].astype(np.float32),
                np.r_[env.observation_space.high, [1., 1.]].astype(np.float32),
                dtype=np.float32)
            self.previous_stamp = None
            self.previous_sequence = None

        def _features(self, obs, info):
            stamp = self.reader.selected_stamp
            seq = self.bridge.sequence
            if self.previous_sequence is not None and seq <= self.previous_sequence:
                raise RuntimeError('Repeated/stale frame sequence in V10 observation')
            _, norm, dt, valid, clipped = self.motion.update(obs, stamp)
            x = np.concatenate([obs, norm]).astype(np.float32)
            if not self.observation_space.contains(x):
                raise ValueError(f'Invalid V10 observation: {x}')
            info = dict(info, frame_dt_s=(stamp-self.previous_stamp if self.previous_stamp is not None else float('nan')),
                        frame_gap=(seq-self.previous_sequence if self.previous_sequence is not None else 0),
                        motion_valid=bool(valid), motion_clipped=bool(clipped))
            self.previous_stamp, self.previous_sequence = stamp, seq
            return x, info

        def reset(self, *, seed=None, options=None):
            self.motion.reset()
            self.previous_stamp = self.previous_sequence = None
            obs, info = self.env.reset(seed=seed, options=options)
            return self._features(obs, info)

        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            x, info = self._features(obs, info)
            return x, reward, terminated, truncated, info
    return V10MotionWrapper


@contextmanager
def live_v10_environment(max_steps=1000000):
    """Own one Gazebo camera/actuator session; use this exact wrapper for future V10 experiments."""
    import gymnasium as gym
    import cv2
    import tracking.runtime_dependencies as base
    from tracking.fresh_frame_bridge import SETTLE_MS
    from control.servo_action import YAW_ACTION_SIGN, PITCH_ACTION_SIGN, MAX_ANGLE_STEP
    if SETTLE_MS != 0 or (YAW_ACTION_SIGN, PITCH_ACTION_SIGN) != (-1., -1.) or MAX_ANGLE_STEP != .1:
        raise RuntimeError('Expected Step 60 reversed joint signs, Step 61 zero delay and 0.1 rad action scale.')
    reader = resetter = env = None
    try:
        backend = base.EdgeTAM(base.EDGE_REPO, base.CHECKPOINT,
            model_config=base.MODEL_CONFIG, precision=base.PRECISION,
            compile_model=base.COMPILE_MODEL, cpu_threads=base.CPU_THREADS,
            keep_frames=base.KEEP_FRAMES, keep_history=base.KEEP_HISTORY,
            state_device='cuda', video_storage_device='cuda', preprocess_device='cuda')
        reader = make_timestamped_reader(base.LatestFrame)()
        observer = base.RLObservation()
        actuator = base.SG90ActionBridge()
        resetter = base.EpisodeReset(servo_bridge=actuator)
        bridge = base.FreshFrameBridge(backend, reader, observer, actuator, resetter)
        raw = base.CameraTrackingEnv(observation_fn=bridge.observation,
            action_fn=bridge.action, reset_fn=bridge.reset_episode,
            max_steps=max_steps, max_lost_steps=4)
        env = make_motion_wrapper(gym)(raw, reader, bridge)
        cv2.namedWindow(base.WINDOW, cv2.WINDOW_AUTOSIZE)
        yield env
    finally:
        try:
            if resetter is not None:
                try:
                    resetter.reset_camera()
                except Exception as exc:
                    print(f'[CLEANUP WARNING] {exc}')
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                try:
                    if reader is not None:
                        reader.close()
                finally:
                    cv2.destroyAllWindows()


def check_model_metadata(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    meta = json.loads(path.with_name('metadata.json').read_text())
    expected = dict(stage='behavioral_cloning_only', yaw_sign=-1, pitch_sign=-1,
                    settle_ms=0, reference_dt_s=.06, ppo_action_bounds=[-1,1])
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f'Incompatible V10 metadata: {key}={meta.get(key)!r}, expected {value!r}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    p.add_argument('--episodes', type=int, default=5)
    p.add_argument('--seconds', type=float, default=30)
    a = p.parse_args()
    if a.episodes < 1 or not math.isfinite(a.seconds) or a.seconds <= 0:
        p.error('Positive episodes and seconds required')
    check_model_metadata(a.model)
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    model = PPO.load(str(a.model), device='cpu')
    model.policy.set_training_mode(False)
    rows, summaries = [], []
    folder = ROOT/'logs'/'step64'
    folder.mkdir(parents=True, exist_ok=True)
    tag = 'v10_bc_'+time.strftime('%Y%m%d_%H%M%S')
    print(f'[STEP 64] deterministic V10 actor; {a.episodes} episodes x {a.seconds:g}s; no PD fallback, no learning')
    print(f'[MODEL] {a.model.resolve()}')
    try:
        with live_v10_environment() as env:
            if model.observation_space != env.observation_space or model.action_space != env.action_space:
                raise ValueError('Model and environment spaces do not match')
            for ep in range(1, a.episodes+1):
                obs, _ = env.reset()
                if not np.allclose(obs[5:7], 0):
                    raise RuntimeError('Nonzero motion on episode reset')
                local = []
                start = time.monotonic()
                reason = 'time_limit'
                while time.monotonic()-start < a.seconds:
                    t = time.monotonic()
                    previous = obs.copy()
                    action, _ = model.predict(previous, deterministic=True)
                    action = np.asarray(action, dtype=np.float32)
                    if not env.action_space.contains(action):
                        raise ValueError(f'Invalid PPO action: {action}')
                    predicted_at = time.monotonic()
                    obs, reward, terminated, truncated, info = env.step(action)
                    end = time.monotonic()
                    visible = int(info['target_visible'])
                    row = dict(episode=ep, step=len(local)+1, elapsed_s=end-start, dt_s=end-t,
                               visible=visible, center_error=(math.hypot(float(obs[0]),float(obs[1]))/math.sqrt(2) if visible else float('nan')),
                               error_x=float(obs[0]), error_y=float(obs[1]), yaw=float(obs[2]), pitch=float(obs[3]),
                               action_yaw=float(action[0]), action_pitch=float(action[1]),
                               reward=float(reward), action_applied=int(info['action_applied']),
                               lost_steps=info['lost_steps'], frame_dt_s=info['frame_dt_s'], frame_gap=info['frame_gap'],
                               motion_valid=int(info['motion_valid']), motion_clipped=int(info['motion_clipped']),
                               normalized_dx=float(obs[5]), normalized_dy=float(obs[6]),
                               prediction_ms=(predicted_at-t)*1000,
                               exceeds_expert_cap=int(np.any(np.abs(action)>.5)),
                               action_at_env_bound=int(np.any(np.abs(action)>=.999)))
                    row.update({f'input_{i}':float(v) for i,v in enumerate(previous)})
                    local.append(row); rows.append(row)
                    if terminated or truncated:
                        reason = 'target_lost' if terminated else 'environment_step_limit'
                        break
                result = dict(episode=ep, **summarize(local,a.seconds,time.monotonic()-start,reason),
                              total_reward=sum(r['reward'] for r in local),
                              mean_prediction_ms=float(np.mean([r['prediction_ms'] for r in local])),
                              expert_cap_exceed_fraction=float(np.mean([r['exceeds_expert_cap'] for r in local])),
                              env_bound_fraction=float(np.mean([r['action_at_env_bound'] for r in local])),
                              motion_valid_fraction=float(np.mean([r['motion_valid'] for r in local])),
                              motion_clipped_fraction=float(np.mean([r['motion_clipped'] for r in local])))
                summaries.append(result)
                print(f'[RESULT {ep}] {reason} steps={result["steps"]} FPS={result["steps_per_s"]:.2f} '
                      f'visibility={result["visible_step_fraction"]:.1%} error={result["mean_visible_error"]:.4f} '
                      f'coverage={result["horizon_visible_fraction"]:.1%} reward={result["total_reward"]:+.2f} '
                      f'predict={result["mean_prediction_ms"]:.3f}ms above_expert_cap={result["expert_cap_exceed_fraction"]:.1%} '
                      f'valid_motion={result["motion_valid_fraction"]:.1%}',flush=True)
    except KeyboardInterrupt:
        print('[STOP] Interrupted; saving collected results.')
    finally:
        save_csv(folder/f'{tag}_steps.csv', rows)
        save_csv(folder/f'{tag}_episodes.csv', summaries)
        if summaries:
            print(f'[SUMMARY] completed={sum(r["completed"] for r in summaries)}/{len(summaries)} '
                  f'mean_rate={np.mean([r["steps_per_s"] for r in summaries]):.2f}/s '
                  f'mean_error={np.mean([r["mean_visible_error"] for r in summaries]):.4f} '
                  f'coverage={np.mean([r["horizon_visible_fraction"] for r in summaries]):.1%}')
        print('[INFO] No model learning or model writes performed.')


if __name__ == '__main__':
    main()
