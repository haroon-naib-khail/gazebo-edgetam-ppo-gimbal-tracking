# Gazebo Camera Tracking with EdgeTAM and PPO

`Camera_RL` tracks a moving quadcopter drone in Gazebo with a simulated SG90 camera gimbal. EdgeTAM follows the drone in the camera feed, and a PPO policy adjusts the gimbal's yaw and pitch to keep the drone centered. Training uses a yellow balloon because its distinct color and simple shape make it easier to detect automatically.

> **Repository layout:** the application uses the sibling folders `../sg90_villa_clean_local/`, `../EdgeTAM_Tracking_Only/`, and `../EdgeTAM_Official/`. Keep these folders beside `Camera_RL` and upload the enclosing project folder to GitHub. Uploading only `Camera_RL/` will omit the Gazebo world, tracker adapter, EdgeTAM source, and checkpoint that the code expects.

## Project contents

- `environment/` — Gymnasium camera tracking environment, reset behavior, action and observation spaces, and reward.
- `observation/` — target, gimbal, and target-motion observations.
- `control/` — Gazebo yaw and pitch command bridge.
- `tracking/` — EdgeTAM bridge, automatic and manual target acquisition, and live frame handling.
- `training/` — offline behavioral cloning and online PPO training.
- `evaluation/` — policy evaluation and experiment diagnostics.
- `models/` — included final demonstration policy, initialization checkpoints, and legacy model.
- `logs/` — recorded experiment data. The normalized Step 62 CSV is used for offline policy initialization.
- `run_camera_rl.py` — check and launch the interactive demonstration.
- `requirements.txt` — Python package reference for this workflow.

## Requirements and environment setup

The live workflow is intended for Linux with a CUDA-capable NVIDIA GPU and a graphical display. It needs:

- Gazebo Sim with the `gz sim` command.
- The ArduPilot Gazebo system plugin. The supplied launcher currently looks in `/usr/local/lib/ardupilot_gazebo`.
- Python 3.10 or newer.
- CUDA-compatible PyTorch and TorchVision, selected for the machine's installed driver and CUDA setup.
- OpenCV built with GStreamer support, plus GStreamer H.264/RTP plugins. The camera stream is received on UDP port 5600.
- Gazebo Transport Python modules compatible with this world (`gz.transport13` and `gz.msgs10` in the development environment).
- The EdgeTAM Python dependencies and model checkpoint in `../EdgeTAM_Official/checkpoints/edgetam.pt`.

From the **enclosing project directory** (the directory containing `Camera_RL/`), create and activate an environment, then install PyTorch/TorchVision using the instructions for the local CUDA platform. Install the remaining Python packages with:

```bash
python -m pip install -r Camera_RL/requirements.txt
```

Install EdgeTAM dependencies using `../EdgeTAM_Official/README.md`. Do not install a generic `opencv-python` wheel over an OpenCV build that already has GStreamer enabled; many generic wheels do not include GStreamer support. Gazebo, the Gazebo Transport bindings, CUDA, and GStreamer are system/external requirements and are not installed by the Python requirements file.

## Start the Gazebo world

From the enclosing project directory, start the villa and its moving targets:

```bash
./sg90_villa_clean_local/run_villa.sh
```

Leave this terminal running. The script starts `gz sim -r villa_world.sdf` and `move_targets_auto.py`. Press `Ctrl+C` to stop both processes.

To launch only the world without the target-motion helper:

```bash
./sg90_villa_clean_local/run_villa_before_auto_targets.sh
```

The scripts set `GZ_SIM_RESOURCE_PATH` relative to their own directory and add `/usr/local/lib/ardupilot_gazebo` to `GZ_SIM_SYSTEM_PLUGIN_PATH`. Update that plugin path in `run_villa_before_auto_targets.sh` if ArduPilot Gazebo is installed elsewhere.

## Run the included policy

With Gazebo running, open a second terminal in the enclosing project directory and activate the Python environment. Check the files and checkpoint first:

```bash
python Camera_RL/run_camera_rl.py --check
```

Start the interactive demo:

```bash
python Camera_RL/run_camera_rl.py
```

To stop automatically after a set time:

```bash
python Camera_RL/run_camera_rl.py --seconds 60
```

The demo loads `Camera_RL/models/final/ppo_camera_rl.zip` and runs the policy deterministically. In the video window, left-click the orange or cyan quadcopter to start tracking it. Right-click to clear the selection. Press `Q` or `Esc` to exit. EdgeTAM inference uses CUDA in this workflow. The same launcher is available as `./sg90_villa_clean_local/run_camera.sh`.

To preview the EdgeTAM mask without moving the gimbal, run `python EdgeTAM_Tracking_Only/track.py` from the enclosing project directory while Gazebo is running. Close the policy demo first so the preview can receive video on UDP port 5600.

## How it works

1. Gazebo publishes the camera stream and provides yaw and pitch command topics for the gimbal.
2. The frame receiver supplies fresh images to EdgeTAM. In the demo, a click on the quadcopter tells EdgeTAM what to follow. During training, a color detector finds the yellow balloon to initialize tracking automatically.
3. The observation includes horizontal and vertical target-centering error, gimbal state, visibility, and normalized target motion.
4. PPO produces bounded yaw and pitch actions. The action bridge maps these values to simulated gimbal commands.
5. The Gymnasium environment calculates reward from tracking quality and actions. When the target is lost, movement is withheld; repeated lost frames end the episode.

## Train a policy

Training uses two stages. First, offline behavioral cloning initializes a policy from normalized demonstrations. Then live PPO fine-tunes the policy while the Gazebo environment is running.

### 1. Build an offline initialization

From the enclosing project directory, use the included normalized demonstration file:

```bash
python Camera_RL/training/behavioral_cloning.py \
  --data Camera_RL/logs/step62/normalized_20261210_105713_steps.csv \
  --batches 3000
```

This stage does not need Gazebo. It validates the dataset and action mapping, then saves a policy under `Camera_RL/models/behavioral_cloning/<run-id>/`. Copy the exact checkpoint path printed in the `[SAVED]` message for the next step.

### 2. Fine-tune with live PPO

Start Gazebo as described above. In a second terminal, run the following from the enclosing project directory, replacing `<run-id>` with the folder created in step 1:

```bash
python Camera_RL/training/train_ppo.py train \
  --model Camera_RL/models/behavioral_cloning/<run-id>/ppo_sg90_yellow_motion_v10_bc.zip \
  --timesteps 4096 \
  --lr 3e-5
```

The default run uses 4,096 environment steps. `--timesteps` must be a positive multiple of 512. Training reads live Gazebo frames, automatically searches for the yellow balloon, and applies actions to the simulated gimbal. New checkpoints, metadata, and CSV logs are saved under `Camera_RL/models/experiments/<run-id>/`.

### 3. Evaluate the trained checkpoint

Use the final checkpoint path printed by the training run:

```bash
python Camera_RL/training/train_ppo.py eval \
  --model Camera_RL/models/experiments/<run-id>/ppo_sg90_yellow_motion_v10_rl_final.zip \
  --episodes 5 \
  --seconds 30
```

Evaluation is deterministic and does not update the model. The interactive launcher currently selects the included `models/final/ppo_camera_rl.zip`; to run a new checkpoint there, change `FINAL_MODEL` in `run_camera_rl.py` to the evaluated checkpoint path.

## Troubleshooting

- **Gazebo does not start:** check that `gz sim` is installed and on `PATH`, and that the ArduPilot plugin path and Gazebo model resources are available.
- **The camera receiver cannot open:** verify the world is running, camera streaming is enabled, UDP port 5600 is free, and OpenCV has GStreamer support. `./sg90_villa_clean_local/enable_stream.sh` enables the camera stream if needed.
- **CUDA or EdgeTAM fails to load:** check the NVIDIA driver, CUDA-compatible PyTorch/TorchVision, EdgeTAM dependencies, and checkpoint path.
- **The demo does not track the drone.** Left-click a visible quadcopter in the camera window to start tracking. If the tracker loses it, click the drone again once it comes into view.
- **Training cannot acquire the balloon.** Check that the yellow balloon is visible in the camera feed so the automatic color detector can find it.
- **Training cannot find the initialization model:** pass the behavioral-cloning checkpoint saved in step 1. The training command validates the initialization metadata.

## Attribution

The EdgeTAM implementation and checkpoint are provided in `../EdgeTAM_Official/`. See its `LICENSE` and `README.md` for upstream attribution, license, and setup notes.
