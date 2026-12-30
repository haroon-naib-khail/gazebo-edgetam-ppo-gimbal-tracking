#!/usr/bin/env python3
"""Step 62: validate frame-time-normalized relative image error in Gazebo.
No training or modification of existing models or project modules.
"""
import argparse
import math
import time
from pathlib import Path
import numpy as np


class TimedMotionObserver:
    """Return delta and equivalent delta over a reference interval (60 ms).
    Time is local frame receipt time, not Gazebo exposure time.
    """
    def __init__(self, reference_s=0.06):
        self.reference_s = reference_s
        self.reset()

    def reset(self):
        self.previous = None
        self.previous_t = None

    def update(self, obs, stamp):
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (5,) or not np.isfinite(obs).all() or not math.isfinite(stamp):
            raise ValueError('Invalid observation or timestamp')
        raw = np.zeros(2, dtype=np.float32)
        normalized = raw.copy()
        dt = float('nan')
        valid = False
        clipped = False
        if obs[4] >= 0.5:
            if self.previous is not None:
                dt = stamp - self.previous_t
                raw = obs[:2] - self.previous
                # Exclude repeated stamps and long interruptions from velocity.
                if 0.005 <= dt <= 0.25:
                    value = raw * (self.reference_s / dt)
                    clipped = bool(np.any(np.abs(value) > 1.0))
                    normalized = np.clip(value, -1, 1).astype(np.float32)
                    valid = True
            self.previous = obs[:2].copy()
            self.previous_t = stamp
        else:
            self.reset()
        return (np.clip(raw, -1, 1).astype(np.float32), normalized, dt, valid, clipped)


def self_test():
    def obs(x, y, visible=1):
        return [x, y, 0, 0.3, visible]
    for dt in (0.03, 0.06, 0.12):
        m = TimedMotionObserver()
        np.testing.assert_allclose(m.update(obs(0, 0), 1)[1], [0, 0])
        result = m.update(obs(2*dt, -dt), 1+dt)
        assert result[3]
        np.testing.assert_allclose(result[1], [0.12, -0.06], atol=1e-6)
        assert not m.update(obs(0, 0, 0), 1.2)[3]
        assert not m.update(obs(.2, .3), 1.3)[3]
        assert not m.update(obs(.3, .4), 2.0)[3]
        m.reset()
        assert not m.update(obs(.5, .5), 3)[3]
    print('[OK] Offline motion normalization, reset, loss and gap tests passed.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['raw','normalized'], default='normalized')
    p.add_argument('--episodes', type=int, default=5)
    p.add_argument('--seconds', type=float, default=30)
    p.add_argument('--self-test', action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test(); return
    if args.episodes < 1 or not math.isfinite(args.seconds) or args.seconds <= 0:
        p.error('Positive episodes and seconds required')
    import cv2
    import tracking.runtime_dependencies as base
    from tracking.fresh_frame_bridge import SETTLE_MS
    from evaluation.pd_diagnostics import summarize, save_csv, pd_action
    if SETTLE_MS != 0:
        raise RuntimeError('Set CAMERA_RL_SETTLE_MS=0 for this benchmark.')

    class TimestampedReader(base.LatestFrame):
        # Keep the original latest-frame protocol; atomically pair frame and time.
        def _receive(self):
            try:
                while not self.closed:
                    ok, frame = self.cap.read()
                    if not ok:
                        break
                    received = time.monotonic()
                    with self.condition:
                        self.frame = frame
                        self.sequence += 1
                        self.received_at = received
                        self.condition.notify_all()
            finally:
                with self.condition:
                    self.closed = True
                    self.condition.notify_all()

        def next(self, previous, timeout=2.0):
            deadline = time.monotonic() + timeout
            with self.condition:
                while self.sequence == previous and not self.closed:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    self.condition.wait(remaining)
                if self.sequence != previous and self.frame is not None:
                    self.selected_stamp = self.received_at
                    return self.sequence, self.frame.copy()
                return previous, None

    reader = resetter = env = None
    rows, summaries = [], []
    folder = Path(__file__).resolve().parents[1] / 'logs' / 'step62'
    folder.mkdir(parents=True, exist_ok=True)
    tag = f'{args.mode}_{time.strftime("%Y%m%d_%H%M%S")}'
    print(f'[STEP 62] mode={args.mode}; reference=60ms; PD KP=0.65 KD=0.08 cap=0.5; no PPO')
    try:
        backend = base.EdgeTAM(base.EDGE_REPO, base.CHECKPOINT,
            model_config=base.MODEL_CONFIG, precision=base.PRECISION,
            compile_model=base.COMPILE_MODEL, cpu_threads=base.CPU_THREADS,
            keep_frames=base.KEEP_FRAMES, keep_history=base.KEEP_HISTORY,
            state_device='cuda', video_storage_device='cuda', preprocess_device='cuda')
        reader = TimestampedReader()
        observer = base.RLObservation()
        actuator = base.SG90ActionBridge()
        resetter = base.EpisodeReset(servo_bridge=actuator)
        bridge = base.FreshFrameBridge(backend, reader, observer, actuator, resetter)
        env = base.CameraTrackingEnv(observation_fn=bridge.observation,
            action_fn=bridge.action, reset_fn=bridge.reset_episode,
            max_steps=1000000, max_lost_steps=4)
        cv2.namedWindow(base.WINDOW, cv2.WINDOW_AUTOSIZE)
        motion = TimedMotionObserver()
        for ep in range(1, args.episodes+1):
            motion.reset()
            obs, _ = env.reset()
            stamp = reader.selected_stamp
            sequence = bridge.sequence
            raw, norm, _, _, _ = motion.update(obs, stamp)
            start = time.monotonic()
            local = []
            reason = 'time_limit'
            while time.monotonic()-start < args.seconds:
                t = time.monotonic()
                features = np.concatenate([obs, raw if args.mode == 'raw' else norm]).astype(np.float32)
                action, saturated = pd_action(features, .65, .08, .5)
                obs, reward, terminated, truncated, info = env.step(action)
                next_stamp = reader.selected_stamp
                next_seq = bridge.sequence
                frame_dt = next_stamp-stamp
                raw, norm, dt, valid, clipped = motion.update(obs, next_stamp)
                end = time.monotonic()
                visible = int(obs[4] >= .5)
                row = dict(episode=ep, step=len(local)+1, elapsed_s=end-start,
                    dt_s=end-t, frame_dt_s=frame_dt, frame_gap=next_seq-sequence,
                    visible=visible, error_x=float(obs[0]), error_y=float(obs[1]),
                    center_error=math.hypot(float(obs[0]),float(obs[1]))/math.sqrt(2) if visible else float('nan'),
                    yaw=float(obs[2]), pitch=float(obs[3]), raw_dx=float(raw[0]), raw_dy=float(raw[1]),
                    normalized_dx=float(norm[0]), normalized_dy=float(norm[1]),
                    velocity_valid=int(valid), motion_clipped=int(clipped),
                    action_yaw=float(action[0]), action_pitch=float(action[1]), saturated=int(saturated),
                    reward=float(reward), action_applied=int(info['action_applied']))
                # Store aligned pre-action features for possible later imitation learning.
                row.update({f'input_{i}':float(v) for i,v in enumerate(features)})
                local.append(row); rows.append(row)
                stamp, sequence = next_stamp, next_seq
                if terminated or truncated:
                    reason = 'target_lost' if terminated else 'environment_step_limit'
                    break
            elapsed = time.monotonic()-start
            intervals = np.array([r['frame_dt_s'] for r in local])
            result = dict(episode=ep, mode=args.mode, **summarize(local,args.seconds,elapsed,reason),
                frame_dt_p50_ms=float(np.median(intervals)*1000),
                frame_dt_p95_ms=float(np.percentile(intervals,95)*1000),
                valid_motion_fraction=sum(r['velocity_valid'] for r in local)/len(local),
                clipped_motion_fraction=sum(r['motion_clipped'] for r in local)/len(local),
                mean_frame_gap=float(np.mean([r['frame_gap'] for r in local])))
            summaries.append(result)
            print(f'[RESULT {ep}] {reason} steps={result["steps"]} FPS={result["steps_per_s"]:.2f} '
                  f'visibility={result["visible_step_fraction"]:.1%} error={result["mean_visible_error"]:.4f} '
                  f'frame_dt_p50={result["frame_dt_p50_ms"]:.1f}ms p95={result["frame_dt_p95_ms"]:.1f}ms '
                  f'valid={result["valid_motion_fraction"]:.1%} clipped={result["clipped_motion_fraction"]:.1%}',flush=True)
    except KeyboardInterrupt:
        print('[STOP] Interrupted')
    finally:
        try:
            if resetter is not None:
                try: resetter.reset_camera()
                except Exception as exc: print(f'[CLEANUP WARNING] {exc}')
        finally:
            try:
                if env is not None: env.close()
                if reader is not None: reader.close()
            finally:
                cv2.destroyAllWindows()
                save_csv(folder/f'{tag}_steps.csv',rows)
                save_csv(folder/f'{tag}_episodes.csv',summaries)
                if summaries:
                    print(f'[SUMMARY] completed={sum(r["completed"] for r in summaries)}/{len(summaries)} '
                          f'mean_rate={np.mean([r["steps_per_s"] for r in summaries]):.2f}/s '
                          f'mean_error={np.mean([r["mean_visible_error"] for r in summaries]):.4f} '
                          f'coverage={np.mean([r["horizon_visible_fraction"] for r in summaries]):.1%}')


if __name__ == '__main__':
    main()
