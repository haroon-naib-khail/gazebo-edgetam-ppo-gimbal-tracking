"""Manual point selection for the existing Gazebo Camera_RL demonstration.
No automatic target detection, training, or model writes.
"""
from pathlib import Path
import sys
import time

import cv2
import numpy as np

WINDOW = 'Camera RL | Manual selection'
ROOT = Path(__file__).resolve().parents[1]


class MouseSelection:
    """Keep the unannotated frame actually displayed when the user clicks."""
    def __init__(self):
        self.shown_frame = None
        self.pending = None

    def on_mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_RBUTTONDOWN:
            self.pending = ('clear', None, None)
        elif event == cv2.EVENT_LBUTTONDOWN and self.shown_frame is not None:
            h, w = self.shown_frame.shape[:2]
            if 0 <= x < w and 0 <= y < h:
                self.pending = ('select', self.shown_frame.copy(), (x, y))

    def take(self):
        pending, self.pending = self.pending, None
        return pending


def draw_frame(frame, box=None, mask=None, status='IDLE'):
    """Draw only on a copy: the model always receives original video pixels."""
    view = frame.copy()
    h, w = view.shape[:2]
    if mask is not None:
        binary = np.asarray(mask, dtype=bool)
        if binary.shape == (h, w) and binary.any():
            x, y, bw, bh = cv2.boundingRect(binary.astype(np.uint8))
            region = view[y:y+bh, x:x+bw]
            shaded = region.copy()
            shaded[binary[y:y+bh, x:x+bw]] = (50, 180, 50)
            cv2.addWeighted(region, .72, shaded, .28, 0, dst=region)
    if box is not None:
        x, y, bw, bh = map(int, box)
        cv2.rectangle(view, (x, y), (x+bw, y+bh), (0, 255, 0), 2)
    # Fixed center, matching the original 768 x 432 RL image coordinates.
    cx, cy = w//2, h//2
    for color, thickness in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.line(view, (cx-12, cy), (cx+12, cy), color, thickness)
        cv2.line(view, (cx, cy-12), (cx, cy+12), color, thickness)
    cv2.rectangle(view, (0, 0), (w-1, 30), (0, 0, 0), -1)
    cv2.putText(view, f'{status} | Left: select | Right: deselect | Q/Esc: quit',
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .50, (255, 255, 255), 1,
                cv2.LINE_AA)
    return view


def run(model_path, seconds=None):
    # Reuse the exact simulation-only modules and trained observation semantics.
    import torch
    from stable_baselines3 import PPO
    from tracking.frame_reader import make_timestamped_reader
    from evaluation.evaluate_pd import TimedMotionObserver
    sys.path.insert(0, str(ROOT.parent / 'EdgeTAM_Tracking_Only'))
    from track import (EdgeTAM, LatestFrame, EDGE_REPO, CHECKPOINT, MODEL_CONFIG,
                       PRECISION, COMPILE_MODEL, CPU_THREADS, KEEP_FRAMES,
                       KEEP_HISTORY, WIDTH, HEIGHT)
    from observation.rl_observation import RLObservation
    from control.servo_action import (SG90ActionBridge, YAW_ACTION_SIGN,
                                      PITCH_ACTION_SIGN, MAX_ANGLE_STEP)

    if (YAW_ACTION_SIGN, PITCH_ACTION_SIGN, MAX_ANGLE_STEP) != (-1., -1., .1):
        raise RuntimeError('Unexpected actuator configuration; expected the validated V10 mapping.')
    torch.set_num_threads(1)
    model = PPO.load(str(model_path), device='cpu')
    model.policy.set_training_mode(False)
    if model.observation_space.shape != (7,) or model.action_space.shape != (2,):
        raise RuntimeError('Expected V10 model with 7 observations and 2 actions.')
    backend = EdgeTAM(EDGE_REPO, CHECKPOINT, model_config=MODEL_CONFIG,
                      precision=PRECISION, compile_model=COMPILE_MODEL,
                      cpu_threads=CPU_THREADS, keep_frames=KEEP_FRAMES,
                      keep_history=KEEP_HISTORY, state_device='cuda',
                      video_storage_device='cuda', preprocess_device='cuda')
    reader = None
    selection = MouseSelection()
    motion = TimedMotionObserver(reference_s=.06)
    selected = False
    box = mask = None
    lost = 0
    seq = 0

    def clear():
        nonlocal selected, box, mask, lost
        selected = False
        box = mask = None
        lost = 0
        motion.reset()
        backend.reset()

    def handle_event(event):
        nonlocal selected, box, mask, lost
        if event is None:
            return False
        kind, clicked_frame, point = event
        if kind == 'clear':
            clear()
            print('[DESELECTED] No further tracking commands.', flush=True)
        elif kind == 'select':
            # start() clears the previous EdgeTAM session internally.
            selected = False
            box = mask = None
            lost = 0
            motion.reset()
            box, mask, *_ = backend.start(clicked_frame, point=point)
            if box is not None:
                selected = True
                print(f'[SELECTED] {point}', flush=True)
            else:
                clear()
                print('[SELECT] No valid mask; click again.', flush=True)
        return True

    try:
        reader = make_timestamped_reader(LatestFrame)()
        observer = RLObservation()
        actuator = SG90ActionBridge()
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW, selection.on_mouse)
        start = time.monotonic()
        print('[READY] Manual selection only. Left-click an object; right-click to deselect; Q/Esc to quit.', flush=True)
        while seconds is None or time.monotonic()-start < seconds:
            seq, frame = reader.next(seq, timeout=.10)
            if frame is None:
                if reader.closed:
                    print('[VIDEO] Stream ended.', flush=True)
                    break
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'), ord('Q'), 27):
                    break
                if key in (ord('r'), ord('R')):
                    clear()
                    selection.take()
                else:
                    event = selection.take()
                    # Do not initialize from a paused/stale video frame.
                    if event is not None and event[0] == 'clear':
                        handle_event(event)
                continue
            if frame.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(f'Unexpected camera frame size: {frame.shape}')
            stamp = reader.selected_stamp
            if selected:
                box, mask, *_ = backend.update(frame)
                lost = lost + 1 if box is None else 0
                if lost >= 4:
                    clear()
                    print('[LOST] Select an object again.', flush=True)
            status = 'TRACKING' if selected and box is not None else ('LOST' if selected else 'IDLE')
            selection.shown_frame = frame
            cv2.imshow(WINDOW, draw_frame(frame, box, mask, status))
            key = cv2.waitKey(1) & 0xff
            if key in (ord('q'), ord('Q'), 27):
                break
            if key in (ord('r'), ord('R')):
                clear()
                selection.take()
                continue
            # Process right-click/reselection BEFORE any command for this frame.
            if handle_event(selection.take()):
                continue
            if not selected or box is None:
                motion.reset()
                continue
            raw = observer.get_observation(box)
            if raw is None or raw[4] < .5:
                motion.reset()
                continue
            _, normalized, *_ = motion.update(raw, stamp)
            obs = np.concatenate((raw, normalized)).astype(np.float32)
            if not model.observation_space.contains(obs):
                motion.reset()
                continue
            action, _ = model.predict(obs, deterministic=True)
            action = np.asarray(action, dtype=np.float32)
            if not model.action_space.contains(action) or not np.isfinite(action).all():
                raise RuntimeError('Invalid PPO action.')
            actuator.apply_action(action)
            # Preserve the validated zero-delay fresh-frame barrier.
            with reader.condition:
                seq = reader.sequence
    finally:
        try:
            if reader is not None:
                reader.close()
        finally:
            cv2.destroyAllWindows()
        print('[STOP] Manual session ended. No model updates.', flush=True)
