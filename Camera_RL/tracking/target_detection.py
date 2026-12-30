import sys
import time
from pathlib import Path

import cv2
import numpy as np

# Import the existing working EdgeTAM tracker
ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(
    0,
    str(ROOT / "EdgeTAM_Tracking_Only")
)

from track import (
    EdgeTAM,
    LatestFrame,
    display_frame,
    EDGE_REPO,
    CHECKPOINT,
    MODEL_CONFIG,
    PRECISION,
    COMPILE_MODEL,
    CPU_THREADS,
    KEEP_FRAMES,
    KEEP_HISTORY,
)


WINDOW = "EdgeTAM - Automatic Target Balloon Tracking"
TARGET_COLOR = "yellow"  # Change to "blue" if needed

INITIAL_ACQUIRE_TIMEOUT = 9.0
LOST_TIMEOUT = 2.5
RETRY_PAUSE = 0.8
STABLE_DETECTIONS = 3


def find_target_balloon(frame):
    """
    Detect a possible Target balloon using HSV color.

    This function only finds the initial selection point.
    EdgeTAM performs the actual tracking.
    """

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    if TARGET_COLOR == "yellow":
        lower = np.array([18, 100, 80])
        upper = np.array([40, 255, 255])

    elif TARGET_COLOR == "blue":
        lower = np.array([90, 100, 70])
        upper = np.array([135, 255, 255])

    else:
        raise ValueError(f"Unsupported target color: {TARGET_COLOR}")

    mask = cv2.inRange(hsv, lower, upper)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((3, 3), np.uint8)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((5, 5), np.uint8)
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    height, width = frame.shape[:2]

    for contour in contours:

        area = cv2.contourArea(contour)

        if not 35 <= area <= 7000:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        if w == 0 or h == 0:
            continue

        if (
            x <= 1
            or y <= 1
            or x + w >= width - 1
            or y + h >= height - 1
        ):
            continue

        aspect_ratio = w / h

        if not 0.60 <= aspect_ratio <= 1.65:
            continue

        perimeter = cv2.arcLength(contour, True)

        if perimeter <= 0:
            continue

        circularity = (
            4 * np.pi * area
            / (perimeter * perimeter)
        )

        if circularity < 0.52:
            continue

        moments = cv2.moments(contour)

        if moments["m00"] <= 0:
            continue

        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])

        score = area * circularity

        candidates.append(
            (score, (cx, cy))
        )

    if not candidates:
        return None

    return max(
        candidates,
        key=lambda candidate: candidate[0]
    )[1]


def valid_box(box):
    return (
        box is not None
        and len(box) >= 4
        and box[2] > 0
        and box[3] > 0
    )


def main():

    # Load your existing fine-tuned EdgeTAM model
    backend = EdgeTAM(
        EDGE_REPO,
        CHECKPOINT,
        model_config=MODEL_CONFIG,
        precision=PRECISION,
        compile_model=COMPILE_MODEL,
        cpu_threads=CPU_THREADS,
        keep_frames=KEEP_FRAMES,
        keep_history=KEEP_HISTORY,
        state_device="cuda",
        video_storage_device="cuda",
        preprocess_device="cuda",
    )

    # Existing GStreamer receiver:
    # UDP 5600 -> 768x432
    reader = LatestFrame()

    cv2.namedWindow(
        WINDOW,
        cv2.WINDOW_AUTOSIZE
    )

    selected = False
    tracked_once = False

    started_at = 0.0
    last_visible = 0.0
    last_attempt = 0.0

    candidate_prev = None
    candidate_streak = 0

    sequence = 0

    box = None
    mask = None

    print(
        "[READY] Automatic Target balloon selection enabled"
    )

    print(
        "[INFO] GStreamer UDP 5600 -> 768x432"
    )

    print(
        "[INFO] No camera or servo control"
    )

    print(
        "[INFO] Press Q to quit"
    )

    try:

        while True:

            sequence, frame = reader.next(
                sequence,
                timeout=1.0
            )

            if frame is None:

                if reader.closed:
                    raise RuntimeError(
                        "Gazebo camera stream ended"
                    )

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

                continue

            if frame.shape[:2] != (432, 768):
                raise RuntimeError(
                    f"Unexpected resolution: {frame.shape}"
                )

            now = time.monotonic()

            candidate =find_target_balloon(frame)

            # ------------------------------------
            # TRACK SELECTED TARGET
            # ------------------------------------

            if selected:

                box, mask, *_ = backend.update(frame)

                if valid_box(box):

                    if not tracked_once:
                        print(
                            f"[TRACK] EdgeTAM acquired {TARGET_COLOR} balloon"
                        )

                    tracked_once = True
                    last_visible = now

                else:

                    elapsed = now - (
                        last_visible
                        if tracked_once
                        else started_at
                    )

                    timeout = (
                        LOST_TIMEOUT
                        if tracked_once
                        else INITIAL_ACQUIRE_TIMEOUT
                    )

                    if elapsed >= timeout:

                        print(
                            "[RECOVER] Target lost. "
                            f"Searching for {TARGET_COLOR} balloon."
                        )

                        backend.reset()

                        selected = False
                        tracked_once = False

                        box = None
                        mask = None

                        candidate_prev = None
                        candidate_streak = 0

                        last_attempt = now

            # ------------------------------------
            # AUTOMATIC TARGET SELECTION
            # ------------------------------------

            if (
                not selected
                and now - last_attempt >= RETRY_PAUSE
            ):

                if candidate is None:

                    candidate_streak = 0
                    candidate_prev = None

                else:

                    if (
                        candidate_prev is not None
                        and np.hypot(
                            candidate[0] - candidate_prev[0],
                            candidate[1] - candidate_prev[1]
                        ) < 30
                    ):

                        candidate_streak += 1

                    else:

                        candidate_streak = 1

                    candidate_prev = candidate

                    if candidate_streak >= STABLE_DETECTIONS:

                        box, mask, *_ = backend.start(
                            frame,
                            point=candidate
                        )

                        selected = True

                        tracked_once = valid_box(box)

                        started_at = now

                        last_visible = (
                            now if tracked_once else 0.0
                        )

                        print(
                            f"[AUTO SELECT] {TARGET_COLOR} balloon at {candidate}"
                        )

                        if tracked_once:
                            print(
                                f"[TRACK] EdgeTAM acquired {TARGET_COLOR} balloon"
                            )

                        candidate_prev = None
                        candidate_streak = 0

            # ------------------------------------
            # DISPLAY
            # ------------------------------------

            view = display_frame(
                frame,
                box,
                mask
            )

            # Display tracking status
            cv2.rectangle(
                view,
                (0, 0),
                (768, 66),
                (0, 0, 0),
                -1
            )

            if not selected and candidate is not None:

                cv2.drawMarker(
                    view,
                    candidate,
                    (0, 255, 255),
                    cv2.MARKER_CROSS,
                    18,
                    2
                )

            if selected and valid_box(box):

                status = "EDGETAM TRACKING"

            elif selected:

                status = "EDGETAM ACQUIRING"

            else:

                status = f"SEARCHING FOR {TARGET_COLOR} BALLOON"

            cv2.putText(
                view,
                status,
                (12, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 255),
                2,
                cv2.LINE_AA
            )

            cv2.imshow(
                WINDOW,
                view
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        reader.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        pass