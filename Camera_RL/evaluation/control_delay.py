#!/usr/bin/env python3
"""Step 57: compare configurable action delays in the Gazebo balloon PD test.

Run beside step56_performance_profile.py. Each invocation starts a fresh test.
No changes to existing source files or saved policies; no PPO training.
"""
import argparse
import math
from pathlib import Path
import time


def action_with_delay(delay_seconds):
    def action(self, command):
        self.actuator.apply_action(command)
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        # Retain the Step 17 freshness barrier: observation() must receive
        # a frame newer than the last frame received at the end of this wait.
        # Receiver sequence is not a simulator exposure timestamp.
        with self.reader.condition:
            self.sequence = self.reader.sequence
    return action


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--settle-ms', type=float, default=100.0)
    parser.add_argument('--episodes', type=int, default=2)
    parser.add_argument('--steps', type=int, default=20)
    args = parser.parse_args()
    if not math.isfinite(args.settle_ms) or not 0 <= args.settle_ms <= 400:
        parser.error('--settle-ms must be between 0 and 400')
    if args.episodes < 1 or args.steps < 1:
        parser.error('--episodes and --steps must be positive')

    import evaluation.performance_profile as profile
    from tracking.fresh_frame_bridge import FreshFrameBridge
    from observation.motion_wrapper import TargetMotionWrapper

    original_action = FreshFrameBridge.action
    FreshFrameBridge.action = action_with_delay(args.settle_ms / 1000.0)
    tag = f'pd_{args.settle_ms:g}ms'
    print(f'[STEP 57] Action settling delay: {args.settle_ms:g} ms', flush=True)
    print('[STEP 57] PD only; original observation/reward/action scaling unchanged.', flush=True)
    profile.install_common()
    step55 = profile.install_pd()
    profiled_step = TargetMotionWrapper.step

    def step_with_error(self, action):
        result = profiled_step(self, action)
        obs = result[0]
        row = profile.step_rows[-1]
        for key, idx in [('error_x', 0), ('error_y', 1), ('yaw', 2), ('pitch', 3)]:
            row[key] = float(obs[idx])
        if row['visible']:
            row['center_error'] = math.hypot(float(obs[0]), float(obs[1])) / math.sqrt(2)
        return result

    TargetMotionWrapper.step = step_with_error
    step55.EPISODES = args.episodes
    step55.MAX_STEPS = args.steps
    try:
        step55.main()
    except KeyboardInterrupt:
        print('\n[STEP 57] Interrupted; reporting collected measurements.')
    finally:
        FreshFrameBridge.action = original_action
        TargetMotionWrapper.step = profiled_step
        rows = profile.step_rows
        if rows:
            errors = [r['center_error'] for r in rows if 'center_error' in r]
            print(f'\n[STEP 57] Visibility: {sum(r["visible"] for r in rows)}/{len(rows)}')
            if errors:
                print(f'[STEP 57] Mean normalized center error (visible only): {sum(errors)/len(errors):.4f}')
            print(f'[STEP 57] Active duration: {sum(r["step_total"] for r in rows)/1000:.2f} seconds')
        print(f'[STEP 57] Summary for {tag} (reusing Step 56 profiler)')
        profile.summary(tag, Path(__file__).resolve().parents[1] / 'logs' / 'step57')


if __name__ == '__main__':
    main()
