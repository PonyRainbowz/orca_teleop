"""Wrist flexion from MediaPipe hand landmarks, relative to a zero pose.

One webcam sees the hand but not the forearm, so the forearm is assumed to stay
still: the wrist angle is how far the palm has turned about its own lateral axis
(index to ring base) since the zero pose. Tilting the whole arm reads as wrist
motion; rest the forearm on something. The zero is the first hand seen, or the
hand at the moment of ``reset()`` (re-zero), so hold the wrist straight then.

Sign: positive is flexion (fingers towards the palm), the ORCA ``wrist`` joint's
sign. Which side of the landmarks is the palm follows from MediaPipe's
handedness label: in the palm frame of ``retargeting.utils``
(x ring->index base, y wrist->middle base, z = x × y), the palm faces +z for a
hand labelled right and -z for one labelled left.
"""

from __future__ import annotations

import numpy as np

WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP = 0, 5, 9, 13


def palm_axes(keypoints: np.ndarray) -> np.ndarray:
    """3x3, columns x (lateral, towards the index), y (wrist -> middle base), z = x × y."""
    p = np.asarray(keypoints, dtype=np.float64)
    y = p[MIDDLE_MCP] - p[WRIST]
    y /= np.linalg.norm(y)
    x = p[INDEX_MCP] - p[RING_MCP]
    x -= (x @ y) * y
    x /= np.linalg.norm(x)
    return np.column_stack([x, y, np.cross(x, y)])


class WristFlexionEstimator:
    """Feed MediaPipe world landmarks (21x3) per frame; get the wrist flexion in degrees.

    ``smoothing`` in [0, 1): exponential smoothing of the angle (0 = none).
    """

    def __init__(self, handedness: str, smoothing: float = 0.5) -> None:
        if handedness not in ("left", "right"):
            raise ValueError(f"handedness must be 'left' or 'right', got {handedness!r}")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError(f"smoothing must be in [0, 1), got {smoothing}")
        self._palm_sign = 1.0 if handedness == "right" else -1.0
        self._smoothing = float(smoothing)
        self._zero: np.ndarray | None = None
        self._angle = 0.0

    @property
    def zeroed(self) -> bool:
        return self._zero is not None

    def reset(self) -> None:
        """Re-zero: the next frame becomes the straight wrist."""
        self._zero = None
        self._angle = 0.0

    def update(self, keypoints: np.ndarray) -> float:
        with np.errstate(invalid="ignore", divide="ignore"):
            axes = palm_axes(keypoints)
        if not np.all(np.isfinite(axes)):
            return self._angle  # degenerate landmarks: keep the last angle
        if self._zero is None:
            self._zero = axes
            self._angle = 0.0
            return 0.0
        # the current wrist->fingers direction in the zero pose's palm frame; its turn about
        # the lateral axis (x) towards the palm is the flexion, sideways (x) parts ignored
        _, y0, z0 = self._zero.T
        y = axes[:, 1]
        angle = float(np.degrees(np.arctan2(self._palm_sign * (y @ z0), y @ y0)))
        self._angle = self._smoothing * self._angle + (1.0 - self._smoothing) * angle
        return self._angle
