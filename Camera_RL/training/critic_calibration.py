#!/usr/bin/env python3
"""Step 67: offline critic diagnostic and bias calibration, no actor updates.
Uses complete 30-second Step 64 BC evaluation episodes and a constant
continuation estimate for fixed-horizon discounted reward proxies.
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models/behavioral_cloning/20261210_093324_880104/ppo_sg90_yellow_motion_v10_bc.zip"
DEFAULT_DATA = ROOT / "logs/step64/v10_bc_20261210_093600_steps.csv"

def proxy_targets(rewards, gamma, horizon, continuation):
    r = np.asarray(rewards, dtype=np.float64)
    if len(r) < horizon:
        raise ValueError("Episode shorter than proxy horizon")
    windows = np.lib.stride_tricks.sliding_window_view(r, horizon)
    return windows @ (gamma ** np.arange(horizon)) + gamma**horizon * continuation

def metrics(y, prediction):
    y = np.asarray(y, dtype=np.float64)
    err = y - np.asarray(prediction, dtype=np.float64)
    variance = float(np.var(y))
    return dict(rmse=float(np.sqrt(np.mean(err**2))),
                bias=float(np.mean(err)),
                explained_variance=float(1-np.var(err)/variance) if variance > 1e-12 else None)

def read_episodes(path):
    groups = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            episode = int(row["episode"])
            x = [float(row[f"input_{i}"]) for i in range(7)]
            r = float(row["reward"])
            groups.setdefault(episode, []).append((int(row["step"]), x, r, int(row["visible"])))
    if len(groups) < 5:
        raise ValueError("Need at least five complete Step 64 episodes")
    episodes = {}
    for ep, rows in groups.items():
        if [r[0] for r in rows] != list(range(1, len(rows)+1)):
            raise ValueError(f"Non-contiguous rows in episode {ep}")
        if any(r[3] != 1 for r in rows):
            raise ValueError("This diagnostic requires the verified fully visible BC episodes")
        x = np.asarray([r[1] for r in rows], dtype=np.float32)
        r = np.asarray([r[2] for r in rows], dtype=np.float64)
        if not np.isfinite(x).all() or not np.isfinite(r).all():
            raise ValueError("Non-finite input/reward")
        episodes[ep] = (x, r)
    return episodes

def make_data(episodes, ids, gamma, horizon, continuation):
    x, y = [], []
    for ep in ids:
        obs, rewards = episodes[ep]
        target = proxy_targets(rewards, gamma, horizon, continuation)
        x.append(obs[:len(target)])
        y.append(target)
    return np.concatenate(x), np.concatenate(y)

def self_test():
    gamma = .99
    r = np.full(200, 1.08)
    y = proxy_targets(r, gamma, 128, 108.)
    assert np.allclose(y, 108.)
    z = proxy_targets(np.array([1., 2., 3.]), .5, 2, 4.)
    assert np.allclose(z, [3., 4.5])
    m = metrics(np.array([1., 2., 3.]), np.array([0., 1., 2.]))
    assert abs(m["rmse"]-1.) < 1e-9 and abs(m["explained_variance"]-1.) < 1e-9
    print("[OK] Proxy return, discount, constant reward and metric tests passed.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--horizon", type=int, default=128)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
        return
    if a.horizon < 1:
        p.error("horizon must be positive")
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    meta = json.loads(a.model.with_name("metadata.json").read_text())
    expected = dict(stage="behavioral_cloning_only", yaw_sign=-1, pitch_sign=-1,
                    settle_ms=0, reference_dt_s=.06, ppo_action_bounds=[-1,1])
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError(f"Incompatible model metadata: {key}")
    model = PPO.load(str(a.model), device="cpu")
    model.policy.set_training_mode(False)
    gamma = float(model.gamma)
    if not np.isclose(gamma, .99):
        raise ValueError("Expected V10 gamma=0.99")
    episodes = read_episodes(a.data)
    ids = sorted(episodes)
    train, test = ids[:-2], ids[-2:]
    mean_reward = float(np.concatenate([episodes[e][1] for e in train]).mean())
    continuation = mean_reward/(1-gamma)
    xt, yt = make_data(episodes, train, gamma, a.horizon, continuation)
    xv, yv = make_data(episodes, test, gamma, a.horizon, continuation)
    for x in (xt,xv):
        if np.any(x < model.observation_space.low-1e-5) or np.any(x > model.observation_space.high+1e-5):
            raise ValueError("Observations outside model bounds")
    def values(x):
        with torch.no_grad():
            return model.policy.predict_values(torch.as_tensor(x, dtype=torch.float32)).cpu().numpy().reshape(-1)
    def show(label,y,v):
        m=metrics(y,v)
        ev=m["explained_variance"]
        print(f"[{label}] RMSE={m['rmse']:.5f} bias={m['bias']:+.5f} EV={ev if ev is not None else 'undefined'}")
        return m
    print(f"[DATA] train_episodes={train} heldout_episodes={test} train_windows={len(xt)} heldout_windows={len(xv)}")
    print(f"[RETURN PROXY] gamma={gamma} horizon={a.horizon} train_reward={mean_reward:.6f} continuation={continuation:.4f}")
    print(f"[HELDOUT TARGET] mean={yv.mean():.4f} std={yv.std():.4f}")
    vt, vv = values(xt), values(xv)
    before = show("BEFORE HELDOUT", yv, vv)
    constant = show("CONSTANT HELDOUT", yv, np.full(len(yv), continuation))
    # Calibrate only scalar output bias from training episodes, never heldout labels.
    shift = float(np.mean(yt-vt))
    bias = model.policy.value_net.bias
    if bias is None or bias.numel() != 1:
        raise RuntimeError("Expected scalar linear critic output bias")
    original = {k:v.detach().clone() for k,v in model.policy.state_dict().items()}
    probe = np.concatenate([xt,xv])
    actor_before = model.predict(probe, deterministic=True)[0]
    with torch.no_grad():
        bias.add_(shift)
    after = show("CALIBRATED HELDOUT", yv, values(xv))
    actor_after = model.predict(probe, deterministic=True)[0]
    changed = [k for k,v in model.policy.state_dict().items() if not torch.equal(v, original[k])]
    actor_diff = float(np.max(np.abs(actor_after-actor_before)))
    print(f"[BIAS] shift={shift:+.5f} changed={changed} actor_max_difference={actor_diff:.9f}")
    if changed != ["value_net.bias"] or actor_diff != 0.:
        raise RuntimeError("Actor invariance or parameter check failed; nothing saved")
    if not np.isfinite(after["rmse"]) or after["rmse"] >= before["rmse"]:
        print("[FAIL] No heldout RMSE improvement; no candidate saved.")
        return
    folder = ROOT/"models"/"calibrated"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=False)
    candidate = folder/"ppo_sg90_yellow_motion_v10_critic_calibrated.zip"
    model.save(str(candidate))
    meta.update(critic="offline_bias_calibrated", critic_calibration=dict(
        source_model=str(a.model.resolve()), source_data=str(a.data.resolve()),
        train_episodes=train, heldout_episodes=test, gamma=gamma, horizon=a.horizon,
        continuation=continuation, bias_shift=shift, before=before,
        after=after, constant=constant, actor_max_difference=actor_diff))
    (folder/"metadata.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n")
    print(f"[SAVED] {candidate}")
    print("[OK] Critic bias calibrated. Actor unchanged. No PPO learning in this step.")
    print("[NOTE] Discounted proxy is not a measured infinite-horizon return. A bias shift cannot improve explained variance.")

if __name__ == "__main__":
    main()
