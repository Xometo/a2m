"""Tests du modèle articulé de la main, sur une main synthétique (sans téléchargement)."""

import os
from pathlib import Path

import numpy as np
import pytest

from a2m.core.mapping import HandPose
from a2m.ui.hand_asset import (
    HandRig,
    RigPart,
    build_brunel_rig,
    component_labels,
    read_stl,
    rotation_about,
    weld,
)

NOTCH_Y = (33.0, 39.0)  # encoche des doigts synthétiques (mm, repère Brunel)


def _tube(
    ys: np.ndarray, cx: float, half_w: float, z_low, z_high: float
) -> np.ndarray:  # (n, 3, 3)
    """Tube fermé le long de y, section rectangulaire ; `z_low(y)` dessine l'encoche."""
    rings = [
        np.array(
            [[cx - half_w, y, z_low(y)], [cx + half_w, y, z_low(y)], [cx + half_w, y, z_high],
             [cx - half_w, y, z_high]]
        )
        for y in ys
    ]  # fmt: skip
    tris = []
    for a, b in zip(rings, rings[1:]):
        for i in range(4):
            j = (i + 1) % 4
            tris += [[a[i], b[i], b[j]], [a[i], b[j], a[j]]]
    for ring, flip in ((rings[0], True), (rings[-1], False)):
        t1, t2 = [ring[0], ring[1], ring[2]], [ring[0], ring[2], ring[3]]
        tris += [t1[::-1], t2[::-1]] if flip else [t1, t2]
    return np.array(tris, dtype=np.float64)


def _flat(_y: float, z: float) -> float:
    return z


def synthetic_hand() -> np.ndarray:
    """Main droite tendue façon Brunel : doigts vers +y, dos vers +z, pouce vers -x."""
    parts = [
        _tube(np.linspace(-100, 0, 60), 0.0, 40.0, lambda y: -15.0, 20.0),  # paume
        _tube(np.linspace(-90, -10, 40), 0.0, 30.0, lambda y: -10.0, 10.0),  # paume intérieure
        _tube(np.linspace(-70, -30, 10), -50.0, 5.0, lambda y: -5.0, 5.0),  # pouce
        _tube(np.array([0.0, 1.0]), 0.0, 1.0, lambda y: 25.0, 26.0),  # vis (ignorée)
    ]
    ys = np.unique(np.concatenate([np.linspace(2, 80, 30), [33, 34.5, 36, 37.5, 39]]))

    def notch(y: float) -> float:
        return -2.0 if NOTCH_Y[0] <= y <= NOTCH_Y[1] else -9.0

    for cx in (-27.0, -9.0, 9.0, 27.0):
        parts.append(_tube(ys, cx, 8.0, notch, 7.5))
    return np.concatenate(parts)


@pytest.fixture(scope="module")
def rig() -> HandRig:
    return build_brunel_rig(synthetic_hand(), source="synthétique")


def _posed(rig: HandRig, pose: HandPose, name: str) -> np.ndarray:
    part = next(p for p in rig.parts if p.name == name)
    m = rig.part_transforms(pose)[name]
    v = part.vertices.astype(np.float64)
    return (np.c_[v, np.ones(len(v))] @ m.T)[:, :3]


def test_read_stl_binary_and_ascii(tmp_path: Path) -> None:
    tri = _tube(np.array([0.0, 1.0, 2.0]), 0.0, 1.0, lambda y: 0.0, 1.0).astype(np.float32)
    binary = tmp_path / "b.stl"
    record = np.zeros(len(tri), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    record["v"] = tri
    binary.write_bytes(b"\0" * 80 + np.uint32(len(tri)).tobytes() + record.tobytes())
    np.testing.assert_array_equal(read_stl(binary), tri)

    ascii_path = tmp_path / "a.stl"
    lines = ["solid t"]
    for t in tri:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {x} {y} {z}" for x, y, z in t]
        lines += ["endloop", "endfacet"]
    ascii_path.write_text("\n".join(lines + ["endsolid t"]), encoding="ascii")
    np.testing.assert_allclose(read_stl(ascii_path), tri, atol=1e-6)

    truncated = tmp_path / "t.stl"
    truncated.write_bytes(binary.read_bytes()[:200])
    with pytest.raises(ValueError):
        read_stl(truncated)


def test_components() -> None:
    a = _tube(np.array([0.0, 5.0]), 0.0, 1.0, lambda y: 0.0, 1.0)
    b = _tube(np.array([0.0, 5.0]), 10.0, 1.0, lambda y: 0.0, 1.0)
    vertices, faces = weld(np.concatenate([a, b]))
    labels = component_labels(faces, len(vertices))
    assert len(vertices) == 16
    assert len(set(labels[: len(a)])) == 1 and len(set(labels[len(a) :])) == 1
    assert labels[0] != labels[-1]


def test_parts_recognised(rig: HandRig) -> None:
    names = [p.name for p in rig.parts]
    assert names == [
        "paume",
        "paume_interieure",
        "index_proximale",
        "index_distale",
        "majeur_proximale",
        "majeur_distale",
        "annulaire_proximale",
        "annulaire_distale",
        "auriculaire_proximale",
        "auriculaire_distale",
        "pouce",
    ]
    assert rig.source == "synthétique"
    parts = {p.name: p for p in rig.parts}
    # Index côté pouce : x Brunel le plus petit → x application le plus grand.
    assert (
        parts["index_proximale"].vertices[:, 0].mean()
        > parts["majeur_proximale"].vertices[:, 0].mean()
    )
    assert parts["pouce"].vertices[:, 0].mean() > 4.0  # pouce vers +x (application)


def test_finger_split_at_notch(rig: HandRig) -> None:
    parts = {p.name: p for p in rig.parts}
    distal = parts["majeur_distale"]
    # Encoche à y = 33..39 mm (Brunel) → z = 3,3..3,9 cm (application).
    assert 3.2 <= distal.pivot[2] <= 4.0
    # Pivot au milieu de la matière restante : z Brunel entre -2 et 7,5 → y app ≈ 0,275.
    assert distal.pivot[1] == pytest.approx(0.275, abs=0.05)
    assert parts["majeur_proximale"].vertices[:, 2].max() <= distal.pivot[2] + 0.3
    assert distal.parent == "majeur_proximale"


def test_rest_pose_is_identity(rig: HandRig) -> None:
    for m in rig.part_transforms(HandPose.uniform(0.0)).values():
        np.testing.assert_allclose(m, np.eye(4), atol=1e-12)


def test_flexion_curls_toward_palm(rig: HandRig) -> None:
    rest = _posed(rig, HandPose.uniform(0.0), "majeur_distale")
    tip_index = np.argmax(rest[:, 2])
    tips = [_posed(rig, HandPose.uniform(f), "majeur_distale")[tip_index] for f in (0.0, 0.5, 1.0)]
    assert tips[1][1] < tips[0][1] - 1.0  # vers -y (paume)
    assert tips[2][2] < tips[1][2] < tips[0][2]  # le bout descend
    # Corps rigide : les distances internes sont conservées.
    posed = _posed(rig, HandPose.uniform(1.0), "majeur_distale")
    np.testing.assert_allclose(
        np.linalg.norm(posed[0] - posed[-1]), np.linalg.norm(rest[0] - rest[-1]), rtol=1e-9
    )


def test_thumb_moves_toward_palm(rig: HandRig) -> None:
    open_ = _posed(rig, HandPose.uniform(0.0), "pouce").mean(axis=0)
    closed = _posed(rig, HandPose.uniform(1.0), "pouce").mean(axis=0)
    assert closed[1] < open_[1]  # côté paume
    assert closed[0] < open_[0]  # vers le centre de la main


def test_save_load_round_trip(rig: HandRig, tmp_path: Path) -> None:
    path = tmp_path / "hand.npz"
    rig.save(path)
    loaded = HandRig.load(path)
    assert [p.name for p in loaded.parts] == [p.name for p in rig.parts]
    assert loaded.source == rig.source
    pose = HandPose((0.3, 0.6, 0.9, 0.1, 1.0))
    for name, m in rig.part_transforms(pose).items():
        np.testing.assert_allclose(loaded.part_transforms(pose)[name], m, atol=1e-6)


def test_load_invalid(tmp_path: Path) -> None:
    bad = tmp_path / "bad.npz"
    np.savez(bad, format_version=np.array(99))
    with pytest.raises(ValueError):
        HandRig.load(bad)
    garbage = tmp_path / "garbage.npz"
    garbage.write_bytes(b"pas un npz")
    with pytest.raises(ValueError):
        HandRig.load(garbage)


def test_rig_validation() -> None:
    v = np.zeros((3, 3), dtype=np.float32)
    f = np.array([[0, 1, 2]], dtype=np.int32)
    with pytest.raises(ValueError):
        HandRig([RigPart("a", v, f), RigPart("a", v, f)])
    with pytest.raises(ValueError):
        HandRig([RigPart("b", v, f, parent="a"), RigPart("a", v, f)])
    with pytest.raises(ValueError):
        HandRig([RigPart("a", v, f, finger="sixieme")])


def test_unrecognised_model() -> None:
    with pytest.raises(ValueError):
        build_brunel_rig(synthetic_hand()[:1000])


def test_rotation_about_fixes_pivot() -> None:
    pivot = np.array([1.0, 2.0, 3.0])
    m = rotation_about(pivot, np.array([0.0, 0.0, 2.0]), np.pi / 2)
    np.testing.assert_allclose(m @ np.r_[pivot, 1.0], np.r_[pivot, 1.0])
    np.testing.assert_allclose(m @ np.r_[pivot + [1, 0, 0], 1.0], np.r_[pivot + [0, 1, 0], 1.0])


# ----------------------------------------------------------------------
# Widget (sans écran : la vue se construit, le rendu OpenGL n'est pas vérifié)
# ----------------------------------------------------------------------

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(scope="module")
def qapp():
    from PyQt6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_hand_view_mesh_and_fallback(qapp, rig: HandRig, tmp_path: Path) -> None:
    from a2m.ui.theme.palette import PALETTE
    from a2m.ui.widgets.hand_view import HandView

    fallback = HandView(PALETTE, model_path=tmp_path / "absent.npz")
    assert not fallback.uses_mesh_model and "absent" in fallback.fallback_reason
    fallback.set_pose(HandPose.uniform(1.0))

    path = tmp_path / "hand.npz"
    rig.save(path)
    view = HandView(PALETTE, model_path=path)
    assert view.uses_mesh_model and view.fallback_reason == ""
    pose = HandPose((1.0, 1.0, 0.0, 0.0, 0.0))
    view.set_pose(pose)
    assert view.pose == pose
    view.apply_palette(PALETTE)
    view.reset_camera()
