"""Offline project checks; no simulator, training, or package changes."""
from pathlib import Path
import subprocess
import sys

def main():
    root=Path(__file__).resolve().parents[1]
    for args in (('run_camera_rl.py','--check'),('-m','evaluation.evaluate_pd','--self-test'),('-m','evaluation.reward_audit','--self-test'),('-m','training.critic_calibration','--self-test'),('-m','training.train_ppo','--help'),('-m','evaluation.evaluate_ppo','--help')):
        subprocess.run([sys.executable,'-B',*args],cwd=root,check=True)
    print('[OK] Offline checks passed.')

if __name__=='__main__': main()
