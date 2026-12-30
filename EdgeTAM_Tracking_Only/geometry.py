"""Target-specific mask association used by the original EdgeTAM tracker."""
import numpy as np


class TargetMaskSelector:
    """Choose the *prompted target's* mask component, not the largest blob.

    EdgeTAM predicts a binary mask for one prompted object. Occasionally that
    mask also contains detached false-positive regions. If the rectangle is
    made from the largest connected component, it can jump to a distractor
    while the original object's mask is still correct.

    This class associates components using the initial click/ROI followed by
    spatial and size consistency. If none can be associated confidently, it
    returns an empty mask and no bounding box. The model's internal mask and
    temporal memory are intentionally never modified here.
    """

    def __init__(self, min_pixels=6):
        self.min_pixels = max(1, int(min_pixels))
        self.reset()

    def reset(self, *, point=None, box=None):
        """Start an identity from an original-frame point or xyxy box."""
        if point is not None and box is not None:
            raise ValueError('Supply either a point or a box, not both.')
        self.seed_point = tuple(map(float, point)) if point is not None else None
        self.seed_box = tuple(map(float, box)) if box is not None else None
        self.last_box = None
        self.last_area = None
        self.velocity = np.zeros(2, dtype=np.float64)
        self.misses = 0

    @staticmethod
    def _center(box):
        x, y, w, h = box
        return np.array([x + w / 2.0, y + h / 2.0], dtype=np.float64)

    @staticmethod
    def _intersection_over_union(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        w = max(0, min(ax + aw, bx + bw) - max(ax, bx))
        h = max(0, min(ay + ah, by + bh) - max(ay, by))
        intersection = w * h
        return intersection / max(1, aw * ah + bw * bh - intersection)

    @staticmethod
    def _distance_to_rectangle(point, box):
        px, py = point
        x, y, w, h = box
        dx = max(x - px, 0, px - (x + w))
        dy = max(y - py, 0, py - (y + h))
        return float(np.hypot(dx, dy))

    def _initial_component(self, candidates):
        """On the prompted frame, prefer the blob actually containing the click."""
        if self.seed_point is not None:
            ranked = sorted(candidates, key=lambda c: (
                self._distance_to_rectangle(self.seed_point, c[1]),
                -c[2],
            ))
            winner = ranked[0]
            # A newly selected target must be close to the prompt. Do not
            # silently start following an unrelated far-away false positive.
            if self._distance_to_rectangle(self.seed_point, winner[1]) > 32:
                return None
            return winner

        if self.seed_box is not None:
            x0, y0, x1, y1 = self.seed_box
            prompt = (x0, y0, max(1, x1 - x0), max(1, y1 - y0))
            winner = max(candidates, key=lambda c: (
                self._intersection_over_union(prompt, c[1]),
                -np.linalg.norm(self._center(prompt) - self._center(c[1]))
                / max(1.0, max(prompt[2:])),
            ))
            if (self._intersection_over_union(prompt, winner[1]) == 0.0 and
                    np.linalg.norm(self._center(prompt) - self._center(winner[1])) >
                    max(32.0, 1.1 * max(prompt[2:]))):
                return None
            return winner

        # Only used by direct callers without a prompt; the live adapter
        # always supplies a point or ROI at initialization.
        return max(candidates, key=lambda c: c[2])

    def _continued_component(self, candidates):
        previous = self.last_box
        size = max(previous[2], previous[3], 12)
        gap = min(self.misses, 5)
        expected = self._center(previous) + self.velocity * (gap + 1)
        max_jump = max(32.0, 1.75 * size) * (1.0 + 0.30 * gap)
        # A large appearance/scale change in one processed frame is suspect,
        # although limited changes are allowed during occlusion or zoom.
        area_limit = 9.0 if self.misses else 6.0
        best = None
        for candidate in candidates:
            _, box, area = candidate
            size_ratio = area / max(float(self.last_area), 1.0)
            if not (1.0 / area_limit <= size_ratio <= area_limit):
                continue
            distance = float(np.linalg.norm(self._center(box) - expected))
            if distance > max_jump:
                continue
            iou = self._intersection_over_union(previous, box)
            # Score predicts the target's location, while discouraging a
            # similarly located false-positive whose size suddenly changes.
            score = (distance / max_jump
                     + 0.23 * abs(np.log(size_ratio))
                     - 0.30 * iou)
            if best is None or score < best[0]:
                best = score, candidate
        return None if best is None else best[1]

    def select(self, mask):
        """Return (target_xywh_or_None, target_only_bool_mask).

        A rejected frame intentionally outputs no control box. Predictions
        remain inside EdgeTAM's own memory as before; only visualization and
        control-facing results are filtered.
        """
        arr = np.asarray(mask)
        if arr.ndim != 2:
            raise ValueError(f'Expected a 2D mask, got {arr.shape}')
        binary = np.ascontiguousarray(arr != 0, dtype=np.uint8)
        if not binary.any():
            self.misses += 1
            return None, np.zeros_like(binary, dtype=bool)

        import cv2
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8)
        candidates = [
            (idx, tuple(int(v) for v in stats[idx, :4]), int(stats[idx, cv2.CC_STAT_AREA]))
            for idx in range(1, count)
            if stats[idx, cv2.CC_STAT_AREA] >= self.min_pixels
        ]
        if not candidates:
            self.misses += 1
            return None, np.zeros_like(binary, dtype=bool)

        choice = (self._initial_component(candidates) if self.last_box is None
                  else self._continued_component(candidates))
        if choice is None:
            self.misses += 1
            return None, np.zeros_like(binary, dtype=bool)

        component_id, box, area = choice
        if self.last_box is not None:
            elapsed = self.misses + 1
            displacement = (self._center(box) - self._center(self.last_box)) / elapsed
            # Do not let a single abrupt re-acquisition create an enormous
            # predicted movement on the next frame.
            speed_limit = 1.5 * max(self.last_box[2], self.last_box[3], 12)
            speed = np.linalg.norm(displacement)
            if speed > speed_limit:
                displacement *= speed_limit / speed
            self.velocity = 0.50 * self.velocity + 0.50 * displacement
        else:
            self.velocity[:] = 0.0
        self.last_box = box
        self.last_area = area
        self.misses = 0
        return box, labels == component_id
