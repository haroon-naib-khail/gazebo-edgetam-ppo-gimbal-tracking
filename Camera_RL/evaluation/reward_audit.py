#!/usr/bin/env python3
"""Step 69: offline reward and tracking-metric audit for the Gazebo balloon experiment."""
import argparse
import csv
import math
import statistics as st
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = {
    "PD": "logs/step62/normalized_20261210_092558_steps.csv",
    "BC": "logs/step64/v10_bc_20261210_093600_steps.csv",
    "RL4096": "logs/step65/ppo_sg90_yellow_motion_v10_rl_final_20261210_094808_675300_steps.csv",
    "RL20480": "logs/step65/ppo_sg90_yellow_motion_v10_rl_final_20261210_102502_737938_steps.csv",
    "CAL4096": "logs/step65/ppo_sg90_yellow_motion_v10_rl_final_20261210_104430_060196_steps.csv",
}
FIELDS = ("episode", "step", "dt_s", "visible", "error_x", "error_y",
          "action_yaw", "action_pitch", "action_applied", "reward")

def expected_reward(ex, ey, visible, action, applied):
    if not visible:
        return -2.0
    d = math.hypot(ex, ey) / math.sqrt(2)
    penalty = 0.01 * sum(x*x for x in action) if applied else 0.0
    return 1 - 2*d + 0.25*max(0., 1-d/0.2) - penalty

def percentile(values, p):
    a = sorted(values)
    if not a:
        return math.nan
    q = (len(a)-1)*p
    i = int(q)
    return a[i] + (a[min(i+1,len(a)-1)]-a[i])*(q-i)

def mean(xs):
    return st.mean(xs) if xs else math.nan

def audit(label, rows):
    groups = {}
    for r in rows:
        groups.setdefault(int(r["episode"]), []).append(r)
    episodes = []
    for ep, group in sorted(groups.items()):
        group.sort(key=lambda r: int(r["step"]))
        if [int(r["step"]) for r in group] != list(range(1,len(group)+1)):
            raise ValueError(f"{label}: nonconsecutive steps in episode {ep}")
        errors, dts, rewards, residuals, penalties, magnitudes, changes = [], [], [], [], [], [], []
        near_time = visible_time = total_time = 0.
        previous = None
        for r in group:
            dt = float(r["dt_s"])
            ex, ey = float(r["error_x"]), float(r["error_y"])
            a = (float(r["action_yaw"]), float(r["action_pitch"]))
            rew = float(r["reward"])
            visible, applied = bool(int(r["visible"])), bool(int(r["action_applied"]))
            if not all(math.isfinite(x) for x in (dt,ex,ey,*a,rew)) or dt <= 0:
                raise ValueError(f"{label}: invalid data in episode {ep}")
            d = math.hypot(ex,ey)/math.sqrt(2)
            total_time += dt
            if visible:
                visible_time += dt
                errors.append(d)
                dts.append(dt)
                if d <= .1:
                    near_time += dt
                penalties.append(.01*sum(x*x for x in a) if applied else 0.)
            if applied:
                magnitudes.append(math.hypot(*a))
                if previous is not None:
                    changes.append(math.hypot(a[0]-previous[0],a[1]-previous[1]))
                previous = a
            else:
                previous = None
            rewards.append(rew)
            residuals.append(abs(rew-expected_reward(ex,ey,visible,a,applied)))
        episodes.append(dict(controller=label, episode=ep, steps=len(group),
            active_s=total_time, visibility=visible_time/total_time,
            center_error=sum(d*dt for d,dt in zip(errors,dts))/visible_time if visible_time else math.nan,
            p95_error=percentile(errors,.95), near_center_fraction=near_time/total_time,
            mean_reward=mean(rewards), reward_residual_max=max(residuals),
            mean_visible_action_penalty=mean(penalties),
            mean_applied_action_norm=mean(magnitudes), mean_action_change=mean(changes)))
    return episodes

def read_rows(path):
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        missing = set(FIELDS)-set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {sorted(missing)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: no data")
    return rows

def self_test():
    assert expected_reward(0,0,True,(0,0),True) == 1.25
    assert expected_reward(0,0,False,(.5,.5),True) == -2.
    assert abs(expected_reward(0,0,True,(.5,.5),True)-1.245)<1e-12
    rows = [dict(episode=1,step=i+1,dt_s=.05,visible=1,error_x=0,error_y=0,
                 action_yaw=0,action_pitch=0,action_applied=1,reward=1.25) for i in range(2)]
    a = audit("test",rows)[0]
    assert a["reward_residual_max"] == 0 and a["near_center_fraction"] == 1
    assert a["mean_action_change"] == 0 and a["center_error"] == 0
    print("[OK] Reward reconstruction and episode metric tests passed.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--self-test",action="store_true")
    p.add_argument("--data",action="append",default=[],metavar="LABEL=CSV",
                   help="Override default comparison files (repeatable).")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    specs=dict(x.split("=",1) for x in args.data) if args.data else DEFAULTS
    all_rows=[]
    for label, filename in specs.items():
        path=Path(filename)
        if not path.is_absolute():
            path=ROOT/path
        if not path.is_file():
            raise SystemExit(f"[ERROR] Missing {path}. Use --data LABEL=CSV to specify the correct file.")
        eps=audit(label,read_rows(path))
        all_rows.extend(eps)
        def avg(k): return mean([x[k] for x in eps])
        print(f"[{label}] episodes={len(eps)} steps={sum(x['steps'] for x in eps)} "
              f"visibility={avg('visibility'):.2%} error={avg('center_error'):.5f} "
              f"mean_episode_p95={avg('p95_error'):.5f} near_center={avg('near_center_fraction'):.2%} "
              f"reward={avg('mean_reward'):.5f} "
              f"action_norm={avg('mean_applied_action_norm'):.5f} "
              f"action_change={avg('mean_action_change'):.5f} "
              f"movement_penalty={avg('mean_visible_action_penalty'):.6f} "
              f"max_reward_residual={max(x['reward_residual_max'] for x in eps):.7f}")
    folder=ROOT/"logs/step69"
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/("audit_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+"_episodes.csv")
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        w.writeheader()
        w.writerows(all_rows)
    print(f"[SAVED] {path}")
    print("[NOTE] Equal-weight episode means; action changes are per observation, not physical servo acceleration.")
    print("[NOTE] Existing episodes are not matched by target trajectory. No model or reward changes.")

if __name__ == "__main__":
    main()
