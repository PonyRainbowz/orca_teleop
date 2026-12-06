"""Tests for the webcam wrist-flexion estimator."""

import numpy as np
import pytest

from orca_teleop.ingress.mediapipe.wrist import WristFlexionEstimator


def _flat_hand(handedness: str) -> np.ndarray:
    """21 landmarks of a flat hand, fingers along +y, palm facing +z (MediaPipe's chirality)."""
    lateral = 1.0 if handedness == "right" else -1.0  # a left hand is the mirror image in x
    p = np.zeros((21, 3))
    for finger, x in enumerate((0.03, 0.02, 0.0, -0.02, -0.035)):  # thumb, index .. pinky
        for joint in range(4):
            p[1 + 4 * finger + joint] = (lateral * x, 0.08 + 0.025 * joint, 0.0)
    return p


def _rot(axis: str, deg: float) -> np.ndarray:
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


@pytest.mark.parametrize("handedness", ["right", "left"])
def test_turn_towards_the_palm_is_positive_flexion(handedness):
    hand = _flat_hand(handedness)
    est = WristFlexionEstimator(handedness, smoothing=0.0)
    assert est.update(hand) == 0.0  # the first hand is the zero
    # fingers swing towards +z, the palm side
    assert est.update(hand @ _rot("x", 25).T) == pytest.approx(25.0)
    assert est.update(hand @ _rot("x", -40).T) == pytest.approx(-40.0)


def test_sideways_turn_is_not_flexion():
    hand = _flat_hand("right")
    est = WristFlexionEstimator("right", smoothing=0.0)
    est.update(hand)
    assert est.update(hand @ _rot("z", 30).T) == pytest.approx(0.0, abs=1e-9)


def test_zero_pose_need_not_face_the_camera():
    tilted = _flat_hand("right") @ (_rot("z", 50) @ _rot("x", -70)).T
    est = WristFlexionEstimator("right", smoothing=0.0)
    est.update(tilted)
    # 20 degrees about the hand's own lateral axis (rotated with it)
    lateral = (_rot("z", 50) @ _rot("x", -70))[:, 0]
    k = np.array(
        [[0, -lateral[2], lateral[1]], [lateral[2], 0, -lateral[0]], [-lateral[1], lateral[0], 0]]
    )
    a = np.radians(20)
    r = np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k
    assert est.update(tilted @ r.T) == pytest.approx(20.0)


def test_rezero_takes_the_next_hand_as_straight():
    hand = _flat_hand("right")
    est = WristFlexionEstimator("right", smoothing=0.0)
    est.update(hand)
    bent = hand @ _rot("x", 30).T
    assert est.update(bent) == pytest.approx(30.0)
    est.reset()
    assert not est.zeroed
    assert est.update(bent) == 0.0
    assert est.update(hand) == pytest.approx(-30.0)


def test_degenerate_landmarks_keep_the_last_angle():
    hand = _flat_hand("right")
    est = WristFlexionEstimator("right", smoothing=0.0)
    est.update(hand)
    angle = est.update(hand @ _rot("x", 10).T)
    assert est.update(np.zeros((21, 3))) == angle


def test_smoothing_lags_towards_the_new_angle():
    hand = _flat_hand("right")
    est = WristFlexionEstimator("right", smoothing=0.5)
    est.update(hand)
    assert est.update(hand @ _rot("x", 20).T) == pytest.approx(10.0)
    assert est.update(hand @ _rot("x", 20).T) == pytest.approx(15.0)
