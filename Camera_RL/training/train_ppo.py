#!/usr/bin/env python3
"""Step 65: short PPO pilot and independent deterministic evaluation in Gazebo.
Preserves the original cloned actor and reuses the validated Step 64 live environment.
"""
import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path
import numpy as np
from evaluation.evaluate_ppo import DEFAULT_MODEL, live_v10_environment, check_model_metadata
from evaluation.pd_diagnostics import summarize, save_csv

ROOT = Path(__file__).resolve().parents[1]
PILOT_ROOT = ROOT / 'models' / 'experiments'
ROLLOUT = 512


def verify_candidate(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    meta = json.loads(path.with_name('metadata.json').read_text())
    if meta.get('stage') == 'behavioral_cloning_only':
        check_model_metadata(path)
    else:
        expected = dict(stage='ppo_pilot_training', yaw_sign=-1, pitch_sign=-1,
                        settle_ms=0, reference_dt_s=.06, ppo_action_bounds=[-1, 1])
        for k, v in expected.items():
            if meta.get(k) != v:
                raise ValueError(f'Incompatible candidate metadata {k}: {meta.get(k)!r}')
    return meta


def check_spaces(model, env):
    if model.observation_space != env.observation_space or model.action_space != env.action_space:
        raise ValueError('Model/environment spaces do not match')


def train(a):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    check_model_metadata(a.model)
    torch.set_num_threads(1)
    run = PILOT_ROOT / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    run.mkdir(parents=True, exist_ok=False)
    print(f'[RUN] {run}', flush=True)
    meta = dict(stage='ppo_pilot_training', source=str(a.model.resolve()), yaw_sign=-1,
                pitch_sign=-1, settle_ms=0, reference_dt_s=.06, ppo_action_bounds=[-1,1],
                seed=a.seed, planned_steps=a.timesteps, n_steps=ROLLOUT, batch_size=64,
                n_epochs=3, learning_rate=a.lr, clip_range=.1, target_kl=.02,
                gamma=.99, gae_lambda=.95, ent_coef=0., vf_coef=.5,
                episode_max_steps=ROLLOUT, max_lost_steps=4)
    (run/'metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
    rows, rollouts = [], []
    class PilotCallback(BaseCallback):
        def __init__(self):
            super().__init__()
            self.last_step_at = None
            self.rollout_start = None
            self.index = 0
            self.local = []
            self.ep_steps = 0
            self.ep_reward = 0.
        def _on_rollout_start(self):
            # At this hook the preceding rollout has already been optimized.
            if self.index:
                self.model.save(str(run/f'ppo_v10_after_{self.num_timesteps:06d}'))
            gap = time.monotonic()-self.last_step_at if self.last_step_at else 0.
            self.index += 1
            self.local = []
            self.rollout_start = time.monotonic()
            print(f'[ROLLOUT {self.index}] previous update/checkpoint gap={gap:.3f}s',flush=True)
        def _on_step(self):
            info = self.locals['infos'][0]
            r = float(self.locals['rewards'][0])
            done = bool(self.locals['dones'][0])
            act = np.asarray(self.locals['clipped_actions'][0])
            distance = info.get('target_distance')
            row = dict(step=self.num_timesteps, rollout=self.index, reward=r,
                       visible=int(info['target_visible']),
                       center_error=float(distance) if distance is not None else float('nan'),
                       action_yaw=float(act[0]), action_pitch=float(act[1]),
                       action_applied=int(info['action_applied']),
                       frame_dt_s=info['frame_dt_s'], motion_valid=int(info['motion_valid']),
                       done=int(done), time_limit=int(info.get('TimeLimit.truncated',False)))
            rows.append(row); self.local.append(row)
            self.ep_steps += 1; self.ep_reward += r
            self.last_step_at = time.monotonic()
            if done:
                print(f'[EPISODE] steps={self.ep_steps} reward={self.ep_reward:+.2f} '
                      f'reason={"step_limit" if row["time_limit"] else "target_lost"}',flush=True)
                self.ep_steps=0; self.ep_reward=0.
            return True
        def _on_rollout_end(self):
            elapsed=time.monotonic()-self.rollout_start
            vis=[r['center_error'] for r in self.local if r['visible']]
            result=dict(rollout=self.index, steps=self.num_timesteps,
                        rate=len(self.local)/max(elapsed,1e-9),
                        mean_reward=float(np.mean([r['reward'] for r in self.local])),
                        visibility=float(np.mean([r['visible'] for r in self.local])),
                        mean_visible_error=float(np.mean(vis)) if vis else float('nan'),
                        target_loss_episodes=sum(r['done'] and not r['time_limit'] for r in self.local))
            rollouts.append(result)
            print(f'[COLLECTED {self.index}] {result}',flush=True)
            save_csv(run/'rollouts.csv',rollouts)
    print('[STEP 65] PPO reward optimization; stochastic training, no PD fallback.')
    print(f'[SOURCE] {a.model.resolve()}')
    print(f'[CONFIG] {a.timesteps} steps; rollout={ROLLOUT}; lr={a.lr:g}; epochs=3; clip=0.1; target_kl=0.02')
    try:
        with live_v10_environment(max_steps=ROLLOUT) as env:
            model = PPO.load(str(a.model), env=env, device='cpu', seed=a.seed,
                             n_steps=ROLLOUT, batch_size=64, n_epochs=3,
                             learning_rate=a.lr, clip_range=.1, target_kl=.02,
                             gamma=.99, gae_lambda=.95, ent_coef=0., vf_coef=.5,
                             verbose=1)
            check_spaces(model,env)
            print(f'[EXPLORATION STD] {model.policy.log_std.detach().exp().cpu().numpy()}')
            model.learn(total_timesteps=a.timesteps, callback=PilotCallback(), reset_num_timesteps=True)
            # learn() returns only after the last collected rollout is optimized.
            final=run/'ppo_sg90_yellow_motion_v10_rl_final.zip'
            model.save(str(final))
            print(f'[SAVED FINAL] {final}',flush=True)
            meta['completed_steps']=int(model.num_timesteps)
            meta['final_model']=final.name
            meta['final_exploration_std']=model.policy.log_std.detach().exp().cpu().numpy().tolist()
            (run/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    except KeyboardInterrupt:
        print('[STOP] Interrupted; only previously completed-update checkpoints are retained. No final model written by the interruption handler.')
    finally:
        save_csv(run/'training_steps.csv',rows)
        save_csv(run/'rollouts.csv',rollouts)
    print('[INFO] Evaluate the candidate deterministically before promoting it.')


def evaluate(a):
    import torch
    from stable_baselines3 import PPO
    verify_candidate(a.model)
    torch.set_num_threads(1)
    model=PPO.load(str(a.model),device='cpu')
    model.policy.set_training_mode(False)
    folder=ROOT/'logs'/'step65'
    folder.mkdir(parents=True,exist_ok=True)
    tag=a.model.stem+'_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    rows, results=[],[]
    print(f'[EVAL] {a.model.resolve()}; deterministic; no updates or PD fallback')
    try:
        with live_v10_environment() as env:
            check_spaces(model,env)
            for ep in range(1,a.episodes+1):
                obs,_=env.reset()
                start=time.monotonic(); local=[]; reason='time_limit'
                while time.monotonic()-start<a.seconds:
                    t=time.monotonic()
                    action,_=model.predict(obs,deterministic=True)
                    action=np.asarray(action,dtype=np.float32)
                    predicted_at=time.monotonic()
                    obs,reward,terminated,truncated,info=env.step(action)
                    end=time.monotonic(); visible=int(info['target_visible'])
                    row=dict(episode=ep,step=len(local)+1,elapsed_s=end-start,dt_s=end-t,
                             visible=visible,center_error=math.hypot(float(obs[0]),float(obs[1]))/math.sqrt(2) if visible else float('nan'),
                             error_x=float(obs[0]),error_y=float(obs[1]),yaw=float(obs[2]),pitch=float(obs[3]),
                             action_yaw=float(action[0]),action_pitch=float(action[1]),reward=float(reward),
                             prediction_ms=(predicted_at-t)*1000,action_applied=int(info['action_applied']),
                             exceeds_expert_cap=int(np.any(np.abs(action)>.5)),frame_dt_s=info['frame_dt_s'],
                             motion_valid=int(info['motion_valid']))
                    local.append(row); rows.append(row)
                    if terminated or truncated:
                        reason='target_lost' if terminated else 'environment_step_limit'; break
                s=dict(episode=ep,**summarize(local,a.seconds,time.monotonic()-start,reason),
                       total_reward=sum(r['reward'] for r in local),
                       mean_reward=float(np.mean([r['reward'] for r in local])),
                       mean_prediction_ms=float(np.mean([r['prediction_ms'] for r in local])),
                       expert_cap_exceed_fraction=float(np.mean([r['exceeds_expert_cap'] for r in local])))
                results.append(s)
                print(f'[RESULT {ep}] {reason} steps={s["steps"]} FPS={s["steps_per_s"]:.2f} '
                      f'visibility={s["visible_step_fraction"]:.1%} error={s["mean_visible_error"]:.4f} '
                      f'coverage={s["horizon_visible_fraction"]:.1%} mean_reward={s["mean_reward"]:+.4f} '
                      f'predict={s["mean_prediction_ms"]:.3f}ms above_expert_cap={s["expert_cap_exceed_fraction"]:.1%}',flush=True)
    except KeyboardInterrupt:
        print('[STOP] Interrupted; preserving collected evaluation data.')
    finally:
        save_csv(folder/f'{tag}_steps.csv',rows); save_csv(folder/f'{tag}_episodes.csv',results)
        if results:
            print(f'[SUMMARY] completed={sum(r["completed"] for r in results)}/{len(results)} '
                  f'mean_rate={np.mean([r["steps_per_s"] for r in results]):.2f}/s '
                  f'mean_error={np.mean([r["mean_visible_error"] for r in results]):.4f} '
                  f'coverage={np.mean([r["horizon_visible_fraction"] for r in results]):.1%} '
                  f'mean_reward={np.mean([r["mean_reward"] for r in results]):+.4f}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='mode',required=True)
    t=sub.add_parser('train'); t.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    t.add_argument('--timesteps',type=int,default=4096); t.add_argument('--lr',type=float,default=3e-5)
    t.add_argument('--seed',type=int,default=42)
    e=sub.add_parser('eval'); e.add_argument('--model',type=Path,required=True)
    e.add_argument('--episodes',type=int,default=5); e.add_argument('--seconds',type=float,default=30)
    a=p.parse_args()
    if a.mode=='train':
        if a.timesteps<ROLLOUT or a.timesteps%ROLLOUT or not math.isfinite(a.lr) or not 0<a.lr<=1e-3:
            p.error('timesteps must be a positive multiple of 512; lr must be in (0, 0.001]')
        train(a)
    else:
        if a.episodes<1 or not math.isfinite(a.seconds) or a.seconds<=0:
            p.error('positive episodes and seconds required')
        evaluate(a)

if __name__=='__main__':
    main()
