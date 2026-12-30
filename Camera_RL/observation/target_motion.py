import numpy as np


class TargetMotionObserver:
    """
    Add relative target motion to the RL observation.

    Input:
        [error_x, error_y, yaw, pitch, visible]

    Output:
        [error_x, error_y, yaw, pitch, visible,
         delta_error_x, delta_error_y]
    """

    def __init__(self):
        self.previous_error = None

    def reset(self):
        """Clear motion history at the start of an episode."""
        self.previous_error = None

    def update(self, observation):

        obs = np.asarray(
            observation,
            dtype=np.float32,
        )

        if obs.shape != (5,):
            raise ValueError(
                "Expected a 5-value observation."
            )

        if not np.all(np.isfinite(obs)):
            raise ValueError(
                "Observation contains invalid values."
            )

        visible = obs[4] >= 0.5

        delta = np.zeros(
            2,
            dtype=np.float32,
        )

        if visible:

            current_error = obs[:2].copy()

            if self.previous_error is not None:

                delta = np.clip(
                    current_error - self.previous_error,
                    -1.0,
                    1.0,
                ).astype(np.float32)

            self.previous_error = current_error

        else:

            # Do not calculate motion while
            # the target is missing.
            self.previous_error = None

        extended = np.concatenate(
            [obs, delta]
        ).astype(np.float32)

        return extended


if __name__ == "__main__":

    print("=" * 45)
    print("STEP 34 - TARGET MOTION TEST")
    print("=" * 45)

    observer = TargetMotionObserver()

    # First observation
    first = observer.update([
        0.20, -0.50, 0.0, 0.30, 1.0
    ])

    print("[FIRST]", first)

    # Balloon moves right and down
    second = observer.update([
        0.30, -0.35, 0.0, 0.30, 1.0
    ])

    print("[SECOND]", second)

    # Balloon moves left and up
    third = observer.update([
        0.10, -0.60, 0.0, 0.30, 1.0
    ])

    print("[THIRD]", third)

    # Target disappears
    lost = observer.update([
        0.0, 0.0, 0.0, 0.30, 0.0
    ])

    print("[LOST]", lost)

    # Target reappears
    recovered = observer.update([
        -0.20, 0.10, 0.0, 0.30, 1.0
    ])

    print("[RECOVERED]", recovered)

    # ----------------------------------
    # VALIDATION
    # ----------------------------------

    assert first.shape == (7,)
    assert second.shape == (7,)

    np.testing.assert_allclose(
        first[5:],
        [0.0, 0.0],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        second[5:],
        [0.10, 0.15],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        third[5:],
        [-0.20, -0.25],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        lost[5:],
        [0.0, 0.0],
        atol=1e-6,
    )

    np.testing.assert_allclose(
        recovered[5:],
        [0.0, 0.0],
        atol=1e-6,
    )

    print()
    print("[OK] Target motion observation passed.")