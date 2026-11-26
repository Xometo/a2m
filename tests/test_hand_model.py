"""Tests de la cinématique de la main virtuelle (sans OpenGL)."""

import math

import numpy as np
import pytest

from a2m.core.mapping import FINGERS, HandPose
from a2m.ui.hand_model import HAND_SPEC, finger_points, hand_points, rotate


def test_rotate_quarter_turn() -> None:
    v = rotate(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.pi / 2)
    np.testing.assert_allclose(v, [0.0, -1.0, 0.0], atol=1e-12)


@pytest.mark.parametrize("spec", HAND_SPEC, ids=[s.name for s in HAND_SPEC])
def test_straight_finger_and_segment_lengths(spec) -> None:
    for flexion in (0.0, 0.4, 1.0):
        pts = finger_points(spec, flexion)
        assert pts.shape == (4, 3)
        np.testing.assert_allclose(np.linalg.norm(np.diff(pts, axis=0), axis=1), spec.lengths)
    straight = finger_points(spec, 0.0)
    direction = np.asarray(spec.direction) / np.linalg.norm(spec.direction)
    np.testing.assert_allclose(straight[-1], np.asarray(spec.base) + sum(spec.lengths) * direction)


@pytest.mark.parametrize("spec", HAND_SPEC[1:], ids=[s.name for s in HAND_SPEC[1:]])
def test_long_fingers_curl_toward_palm(spec) -> None:
    tips = [finger_points(spec, f)[-1] for f in np.linspace(0.0, 1.0, 6)]
    heights = [t[2] for t in tips]
    assert heights == sorted(heights, reverse=True)  # le bout descend
    assert tips[-1][1] < -1.0  # passe côté paume (-y)
    assert tips[-1][2] < spec.base[2] + 1.0  # replié à hauteur de la base


def test_thumb_moves_toward_palm_center() -> None:
    spec = HAND_SPEC[0]
    open_tip = finger_points(spec, 0.0)[-1]
    closed_tip = finger_points(spec, 1.0)[-1]
    assert abs(closed_tip[0]) < abs(open_tip[0])
    assert closed_tip[1] < 0.0


def test_hand_points_follow_pose() -> None:
    pts = hand_points(HandPose((0.0, 1.0, 0.0, 0.0, 0.0)))
    assert list(pts) == list(FINGERS)
    assert pts["index"][-1][2] < pts["majeur"][-1][2]


def test_flexion_out_of_range() -> None:
    with pytest.raises(ValueError):
        finger_points(HAND_SPEC[1], 1.5)


def test_camera_fit_distance() -> None:
    """La caméra recule quand la vue est plus large que haute (angle vertical plus étroit)."""
    from a2m.ui.widgets.hand_view import fit_distance

    assert fit_distance(10.0, 60.0, 400, 400) == pytest.approx(10.0)
    assert fit_distance(10.0, 60.0, 400, 800) == pytest.approx(10.0)  # vue haute : inchangé
    wide = fit_distance(10.0, 60.0, 800, 400)
    assert wide == pytest.approx(
        10.0 * math.tan(math.radians(30)) / (math.tan(math.radians(30)) / 2)
    )
    assert fit_distance(10.0, 60.0, 0, 400) == 10.0  # vue pas encore dimensionnée
