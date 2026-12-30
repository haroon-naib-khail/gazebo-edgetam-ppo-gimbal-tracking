#!/usr/bin/env python3
"""Step 56: measure original Gazebo/EdgeTAM/PD pipeline without changing it.
Place this file inside Camera_RL, beside step55_eval_pd_kd08.py.
Run one mode at a time; both use UDP 5600. No learning or model writes.
"""
import argparse
from collections import defaultdict
from functools import wraps
from pathlib import Path
import csv
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'EdgeTAM_Tracking_Only'))
import track
from geometry import TargetMaskSelector

samples = defaultdict(list)
reader = None
frame_clock = []
step_rows = []
active_step = None
tracking_active = False
last_display = None


def mark_started(args, result):
    global tracking_active
    tracking_active = True


def mark_reset(args, result):
    global tracking_active
    tracking_active = False


def capture_display(args, result):
    global last_display
    now = time.perf_counter()
    if last_display is not None and last_display[1] == tracking_active:
        record("display_interval_selected" if tracking_active else "display_interval_unselected",
               (now - last_display[0]) * 1000)
    last_display = (now, tracking_active)


def record(name, ms):
    samples[name].append(ms)
    if active_step is not None:
        active_step[name] = active_step.get(name, 0.0) + ms


def instrument(owner, name, label, after=None):
    original = getattr(owner, name)

    @wraps(original)
    def wrapped(*args, **kwargs):
        started = time.perf_counter()
        result = original(*args, **kwargs)
        record(label, (time.perf_counter() - started) * 1000)
        if after is not None:
            after(args, result)
        return result

    setattr(owner, name, wrapped)


def snapshot():
    if reader is None:
        return None
    with reader.condition:
        return time.perf_counter(), reader.sequence


def capture_reader(args, result):
    global reader
    reader = args[0]
    frame_clock.append(snapshot())


def capture_frame(args, result):
    point = snapshot()
    if point is not None:
        frame_clock.append(point)


def tracker_stats(args, result):
    backend = args[0]
    record('preprocess', backend.preprocess_ms)
    record('inference_plus_finish', result[2])
    samples['gpu_allocated_GiB'].append(result[3])
    samples['gpu_peak_GiB'].append(result[4])


def install_common():
    instrument(track.LatestFrame, '__init__', 'receiver_open', capture_reader)
    instrument(track.LatestFrame, 'next', 'frame_wait_copy', capture_frame)
    instrument(track.EdgeTAM, 'start', 'target_start', mark_started)
    instrument(track.EdgeTAM, 'update', 'tracker_update', tracker_stats)
    instrument(track.EdgeTAM, '_finish', 'finish_mask_history')
    instrument(TargetMaskSelector, 'select', 'mask_components')
    instrument(track.EdgeTAM, 'reset', 'tracker_reset', mark_reset)
    instrument(track.cv2, 'imshow', 'imshow_submit', capture_display)


def install_pd():
    import tracking.runtime_dependencies as step55
    from tracking.tracker_bridge import AutoTrackingBridge
    from tracking.fresh_frame_bridge import FreshFrameBridge
    from environment.camera_env import CameraTrackingEnv
    from observation.motion_wrapper import TargetMotionWrapper
    from control.servo_action import SG90ActionBridge
    from observation.rl_observation import RLObservation
    from environment.episode_reset import EpisodeReset

    instrument(FreshFrameBridge, 'action', 'action_with_settle')
    instrument(SG90ActionBridge, 'apply_action', 'servo_publish')
    instrument(AutoTrackingBridge, 'observation', 'observation_total')
    instrument(AutoTrackingBridge, '_display', 'display')
    instrument(RLObservation, 'get_observation', 'joint_observation')
    instrument(AutoTrackingBridge, 'reset_episode', 'episode_reset')
    instrument(EpisodeReset, 'reset_camera', 'camera_reset')
    instrument(CameraTrackingEnv, 'reset', 'env_reset')
    original = TargetMotionWrapper.step

    @wraps(original)
    def profiled_step(self, action):
        global active_step
        row = {}
        active_step = row
        before = snapshot()
        started = time.perf_counter()
        try:
            result = original(self, action)
        finally:
            active_step = None
        row['step_total'] = (time.perf_counter() - started) * 1000
        after = snapshot()
        if before and after:
            row['received_frames'] = after[1] - before[1]
            if after[0] > before[0]:
                row['receiver_fps'] = row['received_frames'] / (after[0] - before[0])
        row['visible'] = int(result[0][4] >= 0.5)
        row['action_applied'] = int(result[4]['action_applied'])
        row['reward'] = float(result[1])
        if 'action_with_settle' in row and 'servo_publish' in row:
            row['settle_plus_overhead'] = row['action_with_settle'] - row['servo_publish']
        step_rows.append(row)
        record('step_total', row['step_total'])
        print(f"[PROFILE] step={len(step_rows)} total={row['step_total']:.1f}ms "
              f"action={row.get('action_with_settle', 0):.1f}ms "
              f"tracker={row.get('tracker_update', 0):.1f}ms "
              f"frame_wait={row.get('frame_wait_copy', 0):.1f}ms "
              f"display={row.get('display', 0):.1f}ms "
              f"visible={row['visible']}", flush=True)
        return result

    TargetMotionWrapper.step = profiled_step
    return step55


def summary(mode, output):
    print('\n========== STEP 56 PROFILE ==========', flush=True)
    if len(frame_clock) > 1:
        start, end = frame_clock[0], frame_clock[-1]
        if end[0] > start[0]:
            print(f'Received camera FPS (sample interval): {(end[1]-start[1])/(end[0]-start[0]):.2f}')
    print(f"{'Stage':<29} {'Count':>6} {'Mean':>12} {'P50':>12} {'P95':>12}")
    outrows = []
    for name, values in samples.items():
        if not values:
            continue
        unit = 'GiB' if name.endswith('_GiB') else 'ms'
        mean, p50, p95 = np.mean(values), np.percentile(values, 50), np.percentile(values, 95)
        print(f'{name:<29} {len(values):6d} {mean:9.2f}{unit:>3} {p50:9.2f}{unit:>3} {p95:9.2f}{unit:>3}')
        outrows.append(dict(stage=name, count=len(values), unit=unit, mean=mean, p50=p50, p95=p95))
    for label in ('display_interval_unselected', 'display_interval_selected'):
        if samples[label] and np.mean(samples[label]) > 0:
            print(f'{label}: {1000/np.mean(samples[label]):.2f} submitted frames/s')
    if samples['tracker_update']:
        print(f"EdgeTAM update-only rate: {1000/np.mean(samples['tracker_update']):.2f} updates/s (not display FPS)")
    if step_rows:
        print(f"RL environment active step rate: {1000/np.mean(samples['step_total']):.2f} steps/s (excludes resets and outer-loop printing)")
    print('Nested timings overlap: do not sum all stages.')
    print('Global stage statistics may include reset/initialization observations.')
    output.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d_%H%M%S')
    path = output / f'{mode}_{stamp}_summary.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['stage', 'count', 'unit', 'mean', 'p50', 'p95'])
        writer.writeheader()
        writer.writerows(outrows)
    print(f'[SAVED] {path}')
    if step_rows:
        path = output / f'{mode}_{stamp}_steps.csv'
        keys = sorted(set().union(*(row.keys() for row in step_rows)))
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(step_rows)
        print(f'[SAVED] {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['tracking', 'pd'], default='pd')
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    if args.episodes < 1 or args.steps < 1:
        parser.error('episodes and steps must be positive')
    install_common()
    try:
        if args.mode == 'tracking':
            instrument(track, 'display_frame', 'overlay_only')
            print('[PROFILE] Click the yellow balloon; track for about 30 seconds; Q to finish.')
            track.main()
        else:
            step55 = install_pd()
            step55.EPISODES = args.episodes
            step55.MAX_STEPS = args.steps
            step55.main()
    except KeyboardInterrupt:
        print('\n[PROFILE] Interrupted; reporting collected samples.')
    finally:
        summary(args.mode, Path(__file__).resolve().parents[1] / 'logs' / 'step56')


if __name__ == '__main__':
    main()
