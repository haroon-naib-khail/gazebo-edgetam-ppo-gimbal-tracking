#!/usr/bin/env python3
"""Click-to-track EdgeTAM for Gazebo's H.264/GStreamer camera feed.

Only receives video and performs segmentation tracking. No robot controls.
"""
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from local_edgetam import EdgeTAM

# Read-only RL observation
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "Camera_RL"))
from rl_observation import RLObservation

# Gazebo streaming camera -> OpenCV -> EdgeTAM (no outgoing commands)
PORT = 5600
WIDTH, HEIGHT = 768, 432
EDGE_REPO = Path(__file__).resolve().parent.parent / 'EdgeTAM_Official'
CHECKPOINT = EDGE_REPO / 'checkpoints' / 'edgetam.pt'

# Preserve the original working EdgeTAM inference configuration.
MODEL_CONFIG = 'configs/edgetam.yaml'
PRECISION = 'bf16'
COMPILE_MODEL = False
CPU_THREADS = 1
KEEP_FRAMES = 10
KEEP_HISTORY = 32

WINDOW = 'EdgeTAM | Gazebo Tracking'


def make_pipeline():
    """Receive RTP/H.264, keeping aspect ratio when padding to 768x432."""
    return (
        f'udpsrc port={PORT} '
        'caps="application/x-rtp,media=(string)video,'
        'clock-rate=(int)90000,encoding-name=(string)H264" ! '
        'rtpjitterbuffer latency=50 ! rtph264depay ! h264parse ! '
        'avdec_h264 ! videoconvert ! videoscale add-borders=true ! '
        f'video/x-raw,format=BGR,width={WIDTH},height={HEIGHT},pixel-aspect-ratio=1/1 ! '
        'appsink drop=true max-buffers=1 sync=false'
    )


class LatestFrame:
    """Keep only the newest frame so model inference does not build a backlog."""

    def __init__(self):
        self.cap = cv2.VideoCapture(make_pipeline(), cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            self.cap.release()
            raise RuntimeError(
                'Cannot receive Gazebo video on UDP 5600. Start the villa, enable '
                'streaming, and close other receivers on port 5600. '
                'OpenCV must have GStreamer support.'
            )
        self.condition = threading.Condition()
        self.frame = None
        self.sequence = 0
        self.closed = False
        self.worker = threading.Thread(target=self._receive, daemon=True)
        self.worker.start()

    def _receive(self):
        while not self.closed:
            ok, frame = self.cap.read()
            if not ok:
                break
            with self.condition:
                self.frame = frame
                self.sequence += 1
                self.condition.notify_all()
        with self.condition:
            self.closed = True
            self.condition.notify_all()

    def next(self, previous, timeout=2.0):
        """Return the newest frame after previous, or None on timeout/end."""
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.sequence == previous and not self.closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
            if self.sequence != previous and self.frame is not None:
                return self.sequence, self.frame.copy()
            return previous, None

    def close(self):
        self.closed = True
        self.cap.release()
        self.worker.join(timeout=1.0)


class Selection:
    """Record the click and the exact unannotated video frame clicked."""

    def __init__(self):
        self.shown_frame = None
        self.click = None
        self.reset = False

    def on_mouse(self, event, x, y, flags, userdata):
        if event == cv2.EVENT_RBUTTONDOWN:
            self.reset = True
            self.click = None
        elif event == cv2.EVENT_LBUTTONDOWN and self.shown_frame is not None:
            h, w = self.shown_frame.shape[:2]
            if 0 <= x < w and 0 <= y < h:
                self.click = (self.shown_frame.copy(), (x, y))

    def take_click(self):
        clicked, self.click = self.click, None
        return clicked


def display_frame(frame, box, mask):
    image = frame.copy()
    if mask is not None:
        binary = np.asarray(mask, dtype=bool)
        if binary.shape == image.shape[:2] and binary.any():
            x, y, w, h = cv2.boundingRect(binary.astype(np.uint8))
            region = image[y:y+h, x:x+w]
            shaded = region.copy()
            shaded[binary[y:y+h, x:x+w]] = (50, 180, 50)
            cv2.addWeighted(region, 0.72, shaded, 0.28, 0, dst=region)
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
    cv2.putText(
        image, 'Click: select  |  Right-click/R: reset  |  Q: quit',
        (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2,
        lineType=cv2.LINE_AA,
    )
    return image


def main():
    # Use existing local model/checkpoint; do not download or retrain anything.
    backend = EdgeTAM(
        EDGE_REPO, CHECKPOINT, model_config=MODEL_CONFIG,
        precision=PRECISION, compile_model=COMPILE_MODEL,
        cpu_threads=CPU_THREADS, keep_frames=KEEP_FRAMES,
        keep_history=KEEP_HISTORY, state_device='cuda',
        video_storage_device='cuda', preprocess_device='cuda',
    )

    reader = LatestFrame()
    selection = Selection()
    rl_observer = RLObservation()
    selected = False
    box = mask = None
    last_sequence = 0
    last_observation_print = 0.0
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WINDOW, selection.on_mouse)
    print('[READY] Gazebo UDP 5600 -> 768x432. Left click to track; R/right click to reset; Q to quit.')

    try:
        while True:
            last_sequence, frame = reader.next(last_sequence, timeout=1.0)
            if frame is None:
                if reader.closed:
                    print('[VIDEO] Stream ended.')
                    break
                # Allow keyboard events even if the stream pauses.
                key = cv2.waitKey(1) & 0xff
                if key in (ord('q'), 27):
                    break
                continue
            if frame.shape[:2] != (HEIGHT, WIDTH):
                raise RuntimeError(f'Unexpected frame dimensions: {frame.shape}')

            if selected:
                box, mask, *_ = backend.update(frame)

                now = time.monotonic()

                if now - last_observation_print >= 0.5:

                    # Real EdgeTAM target + real Gazebo joint angles
                    obs = rl_observer.get_observation(box)

                    if obs is not None:
                        print(
                            f"[RL OBS] "
                            f"error_x={obs[0]:+.3f} | "
                            f"error_y={obs[1]:+.3f} | "
                            f"yaw={obs[2]:+.3f} | "
                            f"pitch={obs[3]:+.3f} | "
                            f"visible={int(obs[4])}"
                        )

                    last_observation_print = now

            # Keep mouse coordinates synchronized with the exact frame shown.
            selection.shown_frame = frame
            cv2.imshow(WINDOW, display_frame(frame, box, mask))
            key = cv2.waitKey(1) & 0xff

            if key in (ord('q'), 27):
                break
            if key == ord('r') or selection.reset:
                selection.reset = False
                selection.click = None
                selected = False
                box = mask = None
                backend.reset()
                print('[TRACK] Reset')
                continue

            clicked = selection.take_click()
            if clicked is not None:
                clicked_frame, point = clicked
                box, mask, *_ = backend.start(clicked_frame, point=point)
                selected = True
                print(f'[TRACK] Selected point {point}')
    finally:
        reader.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        pass
