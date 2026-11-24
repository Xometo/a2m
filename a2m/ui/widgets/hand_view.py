"""Main virtuelle 3D (pyqtgraph.opengl) pilotée par une `HandPose`.

Chaque phalange est un cylindre, chaque articulation une sphère ; la paume
est un ellipsoïde et le poignet un cylindre. `set_pose()` ne fait que recalculer
les matrices de transformation : aucune géométrie n'est recréée.
Si PyOpenGL est absent, le widget affiche un message à la place.
"""

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QSurfaceFormat, QVector3D
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from a2m.core.mapping import HandPose
from a2m.ui.hand_model import (
    HAND_SPEC,
    PALM_CENTER,
    PALM_RADII,
    WRIST_RADIUS,
    WRIST_Z,
    hand_points,
)
from a2m.ui.theme.palette import Palette

try:
    import pyqtgraph.opengl as gl
except ImportError:  # PyOpenGL absent
    gl = None

CAMERA = {"distance": 25.0, "elevation": 14.0, "azimuth": -64.0}
CAMERA_CENTER = (0.0, 0.0, 8.0)


def _rgba(color: str) -> tuple[float, float, float, float]:
    return pg.mkColor(color).getRgbF()


def _segment_transform(p0: np.ndarray, p1: np.ndarray, radius: float) -> pg.Transform3D:
    """Transforme le cylindre unitaire (axe z, longueur 1) en segment p0 → p1."""
    v = p1 - p0
    length = float(np.linalg.norm(v))
    u = v / length
    axis = np.cross((0.0, 0.0, 1.0), u)
    s = float(np.linalg.norm(axis))
    t = pg.Transform3D()
    t.translate(*p0)
    if s > 1e-9:
        t.rotate(math.degrees(math.atan2(s, u[2])), *(axis / s))
    elif u[2] < 0:
        t.rotate(180.0, 1.0, 0.0, 0.0)
    t.scale(radius, radius, length)
    return t


def _point_transform(p: np.ndarray, radius: float) -> pg.Transform3D:
    t = pg.Transform3D()
    t.translate(*p)
    t.scale(radius, radius, radius)
    return t


class HandView(QWidget):
    """Vue 3D de la main ; la souris permet de tourner autour."""

    def __init__(self, palette: Palette, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._pose = HandPose.uniform(0.0)
        self._view = None
        if gl is None:
            label = QLabel("Main 3D indisponible : installer PyOpenGL.")
            label.setObjectName("Placeholder")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(label)
            return

        view = gl.GLViewWidget()
        fmt = QSurfaceFormat()
        fmt.setSamples(4)  # anticrénelage
        view.setFormat(fmt)
        view.setCameraPosition(**CAMERA)
        view.opts["center"] = QVector3D(*CAMERA_CENTER)
        view.setMinimumSize(260, 260)
        layout.addWidget(view)
        self._view = view

        cylinder = gl.MeshData.cylinder(rows=1, cols=24, radius=[1.0, 1.0], length=1.0)
        sphere = gl.MeshData.sphere(rows=12, cols=24, radius=1.0)
        self._items: list[gl.GLMeshItem] = []

        def add(meshdata: "gl.MeshData") -> "gl.GLMeshItem":
            item = gl.GLMeshItem(meshdata=meshdata, smooth=True, shader="shaded")
            view.addItem(item)
            self._items.append(item)
            return item

        palm = add(sphere)
        palm_t = pg.Transform3D()
        palm_t.translate(*PALM_CENTER)
        palm_t.scale(*PALM_RADII)
        palm.setTransform(palm_t)
        wrist = add(cylinder)
        wrist.setTransform(
            _segment_transform(
                np.array([0.0, 0.0, WRIST_Z[0]]), np.array([0.0, 0.0, WRIST_Z[1]]), WRIST_RADIUS
            )
        )
        self._segments = [[add(cylinder) for _ in range(3)] for _ in HAND_SPEC]
        self._joints = [[add(sphere) for _ in range(4)] for _ in HAND_SPEC]
        self.apply_palette(palette)
        self.set_pose(self._pose)

    @property
    def is_3d_available(self) -> bool:
        """Faux si PyOpenGL manque (un message remplace la vue)."""
        return self._view is not None

    @property
    def pose(self) -> HandPose:
        """Pose affichée."""
        return self._pose

    def set_pose(self, pose: HandPose) -> None:
        """Affiche une pose."""
        self._pose = pose
        if self._view is None:
            return
        points = hand_points(pose)
        for spec, segs, joints in zip(HAND_SPEC, self._segments, self._joints):
            pts = points[spec.name]
            for i, seg in enumerate(segs):
                seg.setTransform(_segment_transform(pts[i], pts[i + 1], spec.radius))
            for i, joint in enumerate(joints):
                joint.setTransform(_point_transform(pts[i], spec.radius))
        self._view.update()

    def reset_camera(self) -> None:
        """Remet la caméra dans sa position initiale."""
        if self._view is not None:
            self._view.setCameraPosition(**CAMERA)
            self._view.opts["center"] = QVector3D(*CAMERA_CENTER)
            self._view.update()

    def apply_palette(self, palette: Palette) -> None:
        """Recolore la main et le fond."""
        if self._view is None:
            return
        self._view.setBackgroundColor(palette.plot_bg)
        color = _rgba(palette.hand)
        for item in self._items:
            item.setColor(color)
