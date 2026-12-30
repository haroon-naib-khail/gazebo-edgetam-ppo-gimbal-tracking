#!/usr/bin/env python3
"""Offline PPO V10 behavioral cloning using Step 62 normalized demonstrations.
No Gazebo, no servo commands, no old model loading, no PPO reward optimization.
"""
import argparse
import csv
import json
from pathlib import Path
from datetime import datetime
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KP, KD, CAP = .65, .08, .5


def expert(x):
    y = np.clip(KP*x[:, :2] + KD*x[:, 5:7], -CAP, CAP)
    y[x[:, 4] < .5] = 0
    return y.astype(np.float32)


def read_data(path):
    if not path.name.startswith('normalized_') or not path.name.endswith('_steps.csv'):
        raise ValueError('Use the normalized Step 62 steps CSV, not raw motion or episode summaries.')
    x, y, groups = [], [], []
    with path.open(newline='') as f:
        for r in csv.DictReader(f):
            if int(r['action_applied']) != 1:
                continue
            x.append([float(r[f'input_{i}']) for i in range(7)])
            y.append([float(r['action_yaw']), float(r['action_pitch'])])
            groups.append(int(r['episode']))
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.float32)
    groups = np.asarray(groups)
    if len(x) < 100 or len(np.unique(groups)) < 3 or x.shape[1:] != (7,) or y.shape[1:] != (2,):
        raise ValueError('Need at least 100 applied demonstrations from at least three episodes.')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite demonstration data.')
    if not np.allclose(y, expert(x), atol=2e-5, rtol=0):
        raise ValueError('CSV actions do not match normalized PD expert. Check dataset/configuration.')
    return x, y, groups


def synthetic(rng, n, low, high):
    x = rng.uniform(low, high, size=(n, 7)).astype(np.float32)
    # Include both broad error coverage and near-center corrections.
    x[:n//2, :2] *= .25
    x[:, 5:7] *= .25
    x[:, 4] = (rng.random(n) >= .10).astype(np.float32)
    x[x[:, 4] == 0, :2] = 0
    x[x[:, 4] == 0, 5:7] = 0
    return x, expert(x)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--batches', type=int, default=3000)
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()
    if a.batches < 1:
        p.error('--batches must be positive')
    x,y,g = read_data(a.data)
    import gymnasium as gym
    from gymnasium import spaces
    import torch
    from stable_baselines3 import PPO
    from environment.rl_spaces import observation_space, action_space
    rng = np.random.default_rng(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    low = np.r_[observation_space.low, [-1., -1.]].astype(np.float32)
    high = np.r_[observation_space.high, [1., 1.]].astype(np.float32)
    if np.any(x < low-1e-5) or np.any(x > high+1e-5):
        raise ValueError('Demonstrations outside observation bounds.')
    obs_space = spaces.Box(low, high, dtype=np.float32)
    # Offline spaces only. Cannot accidentally call learn() here.
    class OfflineSpec(gym.Env):
        observation_space = obs_space
        def __init__(self):
            self.action_space = action_space
        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return np.array([0,0,0,.3,1,0,0],dtype=np.float32), {}
        def step(self, action):
            raise RuntimeError('Offline initialization only; use the live V10 environment for PPO.')
    held = int(np.unique(g)[-1])
    train = g != held
    xt, yt = x[train], y[train]
    xv, yv = x[~train], y[~train]
    sx, sy = synthetic(rng, 2048, low, high)
    model = PPO('MlpPolicy', OfflineSpec(), device='cpu', seed=a.seed,
                n_steps=512, batch_size=64, learning_rate=1e-4,
                gamma=.99, gae_lambda=.95, ent_coef=0.,
                policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]), log_std_init=float(np.log(.05))))
    actor = list(model.policy.mlp_extractor.policy_net.parameters()) + list(model.policy.action_net.parameters())
    opt = torch.optim.Adam(actor, lr=1e-3)
    print(f'[DATA] {a.data} samples={len(x)} training={len(xt)} heldout={len(xv)} episode={held}')
    print('[STEP 63] New CPU PPO actor; 50% recorded / 50% synthetic expert samples; critic not pretrained.')
    model.policy.set_training_mode(True)
    best, best_state = float('inf'), None
    def predict(z):
        return model.predict(z, deterministic=True)[0]
    def metrics(z, target):
        err = predict(z)-target
        return float(np.mean(np.abs(err))), float(np.sqrt(np.mean(err**2)))
    for it in range(1,a.batches+1):
        idx = rng.integers(len(xt),size=128)
        bx,by = synthetic(rng,128,low,high)
        tx = torch.from_numpy(np.concatenate([xt[idx],bx]))
        ty = torch.from_numpy(np.concatenate([yt[idx],by]))
        pred = model.policy.get_distribution(tx).distribution.mean
        loss = torch.nn.functional.mse_loss(pred,ty)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(actor,1.); opt.step()
        if it % 100 == 0 or it == a.batches:
            model.policy.set_training_mode(False)
            # Select on training demonstrations + independent synthetic validation, not heldout episode.
            ma, rm = metrics(xt,yt); sa,sr = metrics(sx,sy)
            score = rm+sr
            if score < best:
                best=score
                best_state={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
            if it % 500 == 0 or it == a.batches:
                print(f'[BC {it}/{a.batches}] loss={loss.item():.6f} train_RMSE={rm:.5f} synthetic_RMSE={sr:.5f}',flush=True)
            model.policy.set_training_mode(True)
    model.policy.load_state_dict(best_state)
    model.policy.set_training_mode(False)
    cases = np.array([[-.8,0,0,.3,1,0,0],[.8,0,0,.3,1,0,0],[0,-.8,0,.3,1,0,0],[0,.8,0,.3,1,0,0],[0,0,0,.3,1,0,0],[0,0,0,.3,0,0,0],[0,0,0,.3,1,.25,0],[0,0,0,.3,1,-.25,0],[0,0,0,.3,1,0,.25],[0,0,0,.3,1,0,-.25]],dtype=np.float32)
    actions = predict(cases)
    for name, pred, target in zip(['LEFT','RIGHT','UP','DOWN','CENTER','LOST','MOTION RIGHT','MOTION LEFT','MOTION DOWN','MOTION UP'],actions,expert(cases)):
        print(f'[PROBE] {name:12s} predicted={pred} expert={target}')
    mae,rmse = metrics(xv,yv); smae,srmse = metrics(sx,sy)
    print(f'[HELDOUT] MAE={mae:.6f} RMSE={rmse:.6f}')
    print(f'[SYNTHETIC] MAE={smae:.6f} RMSE={srmse:.6f}')
    # Compare motion response to each other, rather than absolute sign near zero.
    checks = bool(actions[0,0]<0<actions[1,0] and actions[2,1]<0<actions[3,1] and np.max(np.abs(actions[4:6]))<.05 and actions[6,0]>actions[7,0] and actions[8,1]>actions[9,1] and rmse<.04 and srmse<.05)
    print('[VALIDATION]', 'PASS' if checks else 'FAIL')
    if not checks:
        raise RuntimeError('Offline criteria failed; no model saved. Inspect results or increase batches.')
    out = ROOT/'models'/'behavioral_cloning' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    model.save(str(out/'ppo_sg90_yellow_motion_v10_bc'))
    metadata=dict(stage='behavioral_cloning_only', source=str(a.data.resolve()), samples=len(x), train_samples=len(xt), heldout_samples=len(xv), heldout_episode=held, heldout_mae=mae, heldout_rmse=rmse, synthetic_rmse=srmse, kp=KP,kd=KD,expert_action_cap=CAP,ppo_action_bounds=[-1,1],yaw_sign=-1,pitch_sign=-1,settle_ms=0,reference_dt_s=.06,seed=a.seed,batches=a.batches,exploration_std=.05,critic='untrained')
    (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(f'[SAVED] {out / "ppo_sg90_yellow_motion_v10_bc.zip"}')
    print('[OK] Offline initialization complete. No live PPO learning yet.')

if __name__=='__main__':
    main()
