#!/usr/bin/env python3
"""Final Camera_RL interactive Gazebo demonstration (no training)."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
FINAL_MODEL = ROOT / 'models/final/ppo_camera_rl.zip'
REQUIRED = ['environment/camera_env', 'environment/episode_reset', 'environment/reward', 'environment/rl_spaces', 'observation/joint_observation', 'observation/rl_observation', 'observation/target_observation', 'observation/target_motion', 'observation/motion_wrapper', 'control/servo_action', 'tracking/reset_helpers', 'tracking/target_detection', 'tracking/tracker_bridge', 'tracking/fresh_frame_bridge', 'tracking/runtime_dependencies', 'evaluation/performance_profile', 'evaluation/control_delay', 'evaluation/pd_diagnostics', 'evaluation/evaluate_pd', 'training/behavioral_cloning', 'evaluation/evaluate_ppo', 'training/train_ppo', 'training/critic_calibration', 'evaluation/reward_audit', 'tracking/frame_reader', 'tracking/manual_tracking', 'rl_observation']


def check(root, model):
    paths = [root / (name + '.py') for name in REQUIRED]
    paths += [model, model.with_name('metadata.json'),
              root.parent / 'EdgeTAM_Official/checkpoints/edgetam.pt']
    paths += [root.parent / 'EdgeTAM_Tracking_Only' / name for name in ('track.py', 'local_edgetam.py', 'geometry.py')]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise RuntimeError('Required files missing:\n' + '\n'.join(missing))
    meta = json.loads(model.with_name('metadata.json').read_text())
    expected = dict(stage='ppo_pilot_training', yaw_sign=-1, pitch_sign=-1,
                    settle_ms=0, reference_dt_s=.06, ppo_action_bounds=[-1, 1],
                    completed_steps=4096, final_model=model.name)
    for key, value in expected.items():
        if meta.get(key) != value:
            raise RuntimeError(f'Unexpected final model metadata {key}: {meta.get(key)!r}')
    with zipfile.ZipFile(model) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise RuntimeError(f'Model ZIP integrity error: {bad}')
    print('[OK] Required files, final model metadata and ZIP integrity checked.', flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='Check files and model only; no Gazebo or ML imports.')
    p.add_argument('--seconds', type=float, default=None,
                   help='Optional session duration in seconds; default: until Q/Esc.')
    a = p.parse_args()
    if a.seconds is not None and (not math.isfinite(a.seconds) or a.seconds <= 0):
        p.error('Seconds must be positive and finite.')
    try:
        check(ROOT, FINAL_MODEL)
        if a.check:
            return 0
        os.chdir(ROOT)
        os.environ['CAMERA_RL_SETTLE_MS'] = '0'
        from tracking.manual_tracking import run
        run(FINAL_MODEL, seconds=a.seconds)
        return 0
    except KeyboardInterrupt:
        return 0
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f'[ERROR] {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
