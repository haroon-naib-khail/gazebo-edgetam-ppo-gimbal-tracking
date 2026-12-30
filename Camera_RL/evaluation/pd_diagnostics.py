#!/usr/bin/env python3
"""Step 59: PD gain and target-loss diagnostic in the Gazebo balloon scene.
No PPO training, source edits or model writes. Run one configuration per process.
"""
import argparse
import csv
import math
from pathlib import Path
import time


def summarize(rows, horizon, elapsed, reason):
    active = sum(r['dt_s'] for r in rows)
    visible = [r for r in rows if r['visible']]
    visible_time = sum(r['dt_s'] for r in visible)
    return dict(steps=len(rows), elapsed_s=elapsed,
                steps_per_s=len(rows)/active if active else 0.0,
                visible_step_fraction=len(visible)/len(rows) if rows else 0.0,
                visible_time_fraction=visible_time/active if active else 0.0,
                horizon_visible_fraction=min(1.0, visible_time/horizon),
                mean_visible_error=(sum(r['center_error']*r['dt_s'] for r in visible)/visible_time
                                    if visible_time else float('nan')),
                completed=int(reason == 'time_limit'), reason=reason)


def save_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f'[SAVED] {path}', flush=True)


def pd_action(obs, kp, kd, max_action):
    import numpy as np
    if obs[4] < 0.5:
        return np.zeros(2, dtype=np.float32), False
    raw = kp * obs[:2] + kd * obs[5:7]
    return np.clip(raw, -max_action, max_action).astype(np.float32), bool(np.any(np.abs(raw) > max_action))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settle-ms', type=float, default=0)
    parser.add_argument('--seconds', type=float, default=10)
    parser.add_argument('--episodes', type=int, default=5)
    parser.add_argument('--kp', type=float, default=0.35)
    parser.add_argument('--kd', type=float, default=0.08)
    parser.add_argument('--max-action', type=float, default=0.5)
    args = parser.parse_args()
    if not math.isfinite(args.settle_ms) or not 0 <= args.settle_ms <= 400:
        parser.error('--settle-ms must be in [0, 400]')
    if not math.isfinite(args.seconds) or args.seconds <= 0 or args.episodes < 1:
        parser.error('--seconds and --episodes must be positive')
    if not all(math.isfinite(x) for x in (args.kp, args.kd, args.max_action)) or not (0 <= args.kp <= 1 and 0 <= args.kd <= 1 and 0 < args.max_action <= 1):
        parser.error('gains must be in [0,1], max-action in (0,1]')
    import numpy as np
    import cv2
    from tracking.target_detection import find_target_balloon
    import tracking.runtime_dependencies as base
    from evaluation.control_delay import action_with_delay

    class TimedBridge(base.FreshFrameBridge):
        action = action_with_delay(args.settle_ms/1000.0)

        def _display(self, frame, box=None, mask=None):
            self.last_frame = frame
            return super()._display(frame, box, mask)

    reader = resetter = env = None
    rows, summaries = [], []
    out = Path(__file__).resolve().parents[1] / 'logs' / 'step59'
    out.mkdir(parents=True, exist_ok=True)
    tag = f'pd_kp{args.kp:g}_kd{args.kd:g}_cap{args.max_action:g}_{args.settle_ms:g}ms_{time.strftime("%Y%m%d_%H%M%S")}'
    print(f'[STEP 59] delay={args.settle_ms:g}ms horizon={args.seconds:g}s episodes={args.episodes}')
    print(f'[STEP 59] KP={args.kp:g} KD={args.kd:g} cap={args.max_action:g}; original action scaling and four-step loss rule; no PPO.')
    try:
        backend = base.EdgeTAM(base.EDGE_REPO, base.CHECKPOINT,
            model_config=base.MODEL_CONFIG, precision=base.PRECISION,
            compile_model=base.COMPILE_MODEL, cpu_threads=base.CPU_THREADS,
            keep_frames=base.KEEP_FRAMES, keep_history=base.KEEP_HISTORY,
            state_device='cuda', video_storage_device='cuda', preprocess_device='cuda')
        reader = base.LatestFrame()
        observer = base.RLObservation()
        actuator = base.SG90ActionBridge()
        resetter = base.EpisodeReset(servo_bridge=actuator)
        bridge = TimedBridge(backend, reader, observer, actuator, resetter)
        env = base.TargetMotionWrapper(base.CameraTrackingEnv(
            observation_fn=bridge.observation, action_fn=bridge.action,
            reset_fn=bridge.reset_episode, max_steps=1000000, max_lost_steps=4))
        cv2.namedWindow(base.WINDOW, cv2.WINDOW_AUTOSIZE)
        for episode in range(1, args.episodes+1):
            reset_start = time.perf_counter()
            obs, _ = env.reset()
            reset_s = time.perf_counter()-reset_start
            initial_x, initial_y = float(obs[0]), float(obs[1])
            print(f'[EPISODE {episode}] initial error=({initial_x:+.3f},{initial_y:+.3f}) reset={reset_s:.2f}s')
            start = time.perf_counter()
            local = []
            reason = 'time_limit'
            last_visible = obs.copy()
            first_loss_frame = None
            first_loss_info = None
            while time.perf_counter()-start < args.seconds:
                t = time.perf_counter()
                previous = obs.copy()
                action, saturated = pd_action(obs, args.kp, args.kd, args.max_action)
                obs, reward, terminated, truncated, info = env.step(action)
                visible = int(obs[4] >= 0.5)
                hsv_found = None
                if not visible:
                    # Existing HSV detector is diagnostic only, never a controller input.
                    point = find_target_balloon(bridge.last_frame)
                    hsv_found = int(point is not None)
                    if first_loss_frame is None:
                        first_loss_frame = bridge.last_frame.copy()
                        first_loss_info = (float(last_visible[0]), float(last_visible[1]), hsv_found)
                else:
                    last_visible = obs.copy()
                end = time.perf_counter()
                row = dict(episode=episode, step=len(local)+1, elapsed_s=end-start,
                           dt_s=end-t, visible=visible, error_x=float(obs[0]), error_y=float(obs[1]),
                           center_error=math.hypot(float(obs[0]),float(obs[1]))/math.sqrt(2) if visible else float('nan'),
                           yaw=float(obs[2]), pitch=float(obs[3]), reward=float(reward),
                           action_applied=int(info['action_applied']),
                           action_yaw=float(action[0]), action_pitch=float(action[1]),
                           saturated=int(saturated), lost_steps=int(info['lost_steps']),
                           actual_delta_yaw=float(obs[2]-previous[2]),
                           actual_delta_pitch=float(obs[3]-previous[3]),
                           hsv_candidate_when_lost=hsv_found)
                local.append(row)
                rows.append(row)
                if terminated or truncated:
                    reason = 'target_lost' if terminated else 'environment_step_limit'
                    break
            elapsed = time.perf_counter()-start
            missing = [r for r in local if not r['visible']]
            applied = [r for r in local if r['action_applied']]
            result = dict(episode=episode, settle_ms=args.settle_ms, horizon_s=args.seconds,
                          kp=args.kp, kd=args.kd, max_action=args.max_action,
                          saturation_fraction=sum(r['saturated'] for r in applied)/len(applied) if applied else 0.0,
                          missing_steps=len(missing),
                          hsv_candidate_on_missing=sum(r['hsv_candidate_when_lost'] == 1 for r in missing),
                          initial_error_x=initial_x, initial_error_y=initial_y, reset_s=reset_s,
                          **summarize(local, args.seconds, elapsed, reason))
            summaries.append(result)
            print(f"[RESULT {episode}] {reason} time={elapsed:.2f}s steps={result['steps']} "
                  f"rate={result['steps_per_s']:.2f}/s visibility={result['visible_step_fraction']:.1%} "
                  f"horizon_coverage={result['horizon_visible_fraction']:.1%} error={result['mean_visible_error']:.4f}", flush=True)
            print(f"[DIAGNOSTIC {episode}] saturated={result['saturation_fraction']:.1%} "
                  f"HSV candidate during missing frames={result['hsv_candidate_on_missing']}/{len(missing)}")
            if first_loss_info is not None:
                x, y, found = first_loss_info
                print(f'[FIRST LOSS] last visible error=({x:+.3f},{y:+.3f}) HSV candidate={found}')
                path = out / f'{tag}_episode{episode}_first_missing.png'
                if cv2.imwrite(str(path), first_loss_frame):
                    print(f'[SAVED] {path}')
                else:
                    print(f'[WARNING] Could not save {path}')
    except KeyboardInterrupt:
        print('[STOP] Interrupted; retaining collected data.')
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
                if reader is not None:
                    reader.close()
            finally:
                cv2.destroyAllWindows()
                save_csv(out / f'{tag}_steps.csv', rows)
                save_csv(out / f'{tag}_episodes.csv', summaries)
                if summaries:
                    n = len(summaries)
                    print(f'[SUMMARY] completed={sum(r["completed"] for r in summaries)}/{n} '
                          f'mean_rate={sum(r["steps_per_s"] for r in summaries)/n:.2f}/s '
                          f'mean_horizon_coverage={sum(r["horizon_visible_fraction"] for r in summaries)/n:.1%}')


if __name__ == '__main__':
    main()
