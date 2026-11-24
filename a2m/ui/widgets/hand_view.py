"""Main virtuelle 3D (pyqtgraph.opengl) pilotée par une `HandPose`.

Deux modèles possibles :
- **maillé** : le modèle articulé de la Brunel Hand (`HandRig`, fichier `.npz`
  préparé par `scripts/fetch_hand_model.py`) ;
- **procédural** (repli si le fichier est absent ou invalide) : cylindres pour
  les phalanges, sphères pour les articulations, ellipsoïde pour la paume.

`set_pose()` ne fait que recalculer des matrices de transformation : aucune
géométrie n'est recréée. Si PyOpenGL est absent, un message remplace la vue.
"""

import math
from functools import cache
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QSurfaceFormat, QVector3D
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from a2m.core.mapping import HandPose
from a2m.ui.hand_asset import HandRig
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
    from pyqtgraph.opengl.shaders import FragmentShader, ShaderProgram, VertexShader
except ImportError:  # PyOpenGL absent
    gl = None

PROCEDURAL_CAMERA = {"distance": 25.0, "elevation": 14.0, "azimuth": -64.0}
PROCEDURAL_CENTER = (0.0, 0.0, 8.0)
MESH_ELEVATION = 14.0
MESH_AZIMUTH = -64.0
MESH_DISTANCE_FACTOR = 1.1  # distance caméra / plus grande dimension du modèle

# Éclairage : lumière principale venant de la caméra, appoint latéral, liseré.
# (Le shader « shaded » de pyqtgraph éclaire les faces tournées à l'opposé de
# la caméra : une paume vue de face y paraît presque noire.)
_VERTEX_SHADER = """
uniform mat4 u_mvp;
uniform mat3 u_normal;
attribute vec4 a_position;
attribute vec3 a_normal;
attribute vec4 a_color;
varying vec4 v_color;
varying vec3 v_normal;
void main() {
    v_normal = normalize(u_normal * a_normal);
    v_color = a_color;
    gl_Position = u_mvp * a_position;
}
"""
_FRAGMENT_SHADER = """
#ifdef GL_ES
precision mediump float;
#endif
varying vec4 v_color;
varying vec3 v_normal;
void main() {
    vec3 n = normalize(v_normal);
    float key = max(dot(n, normalize(vec3(0.35, 0.45, 1.0))), 0.0);
    float fill = max(dot(n, normalize(vec3(-0.7, -0.3, 0.4))), 0.0);
    float rim = pow(1.0 - abs(n.z), 3.0);
    vec3 rgb = v_color.rgb * (0.22 + 0.68 * key + 0.18 * fill + 0.12 * rim);
    gl_FragColor = vec4(min(rgb, vec3(1.0)), v_color.a);
}
"""


@cache
def _shader() -> "ShaderProgram":
    """Programme de shader partagé par toutes les vues (créé à la première utilisation)."""
    return ShaderProgram(
        "a2m_hand", [VertexShader(_VERTEX_SHADER), FragmentShader(_FRAGMENT_SHADER)]
    )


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


def load_rig(path: Path | None) -> tuple[HandRig | None, str]:
    """Charge le modèle maillé ; renvoie (modèle ou None, raison de l'absence)."""
    if path is None:
        return None, "aucun modèle configuré"
    path = Path(path)
    if not path.exists():
        return None, f"{path} absent (lancer scripts/fetch_hand_model.py)"
    try:
        return HandRig.load(path), ""
    except ValueError as exc:
        return None, str(exc)


class HandView(QWidget):
    """Vue 3D de la main ; la souris permet de tourner autour."""

    def __init__(
        self, palette: Palette, model_path: Path | None = None, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._pose = HandPose.uniform(0.0)
        self._view = None
        self._rig, self._fallback_reason = load_rig(model_path)
        self._items: list = []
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
        view.setMinimumSize(260, 260)
        layout.addWidget(view)
        self._view = view

        if self._rig is not None:
            self._build_mesh(self._rig)
        else:
            self._build_procedural()
        self.reset_camera()
        self.apply_palette(palette)
        self.set_pose(self._pose)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _add(self, meshdata: "gl.MeshData") -> "gl.GLMeshItem":
        item = gl.GLMeshItem(meshdata=meshdata, smooth=True, shader=_shader())
        self._view.addItem(item)
        self._items.append(item)
        return item

    def _build_mesh(self, rig: HandRig) -> None:
        self._part_items = {
            p.name: self._add(gl.MeshData(vertexes=p.vertices, faces=p.faces)) for p in rig.parts
        }
        all_v = np.concatenate([p.vertices for p in rig.parts])
        lo, hi = all_v.min(axis=0), all_v.max(axis=0)
        self._mesh_center = (lo + hi) / 2
        self._mesh_size = float((hi - lo).max())

    def _build_procedural(self) -> None:
        cylinder = gl.MeshData.cylinder(rows=1, cols=24, radius=[1.0, 1.0], length=1.0)
        sphere = gl.MeshData.sphere(rows=12, cols=24, radius=1.0)
        palm = self._add(sphere)
        palm_t = pg.Transform3D()
        palm_t.translate(*PALM_CENTER)
        palm_t.scale(*PALM_RADII)
        palm.setTransform(palm_t)
        wrist = self._add(cylinder)
        wrist.setTransform(
            _segment_transform(
                np.array([0.0, 0.0, WRIST_Z[0]]), np.array([0.0, 0.0, WRIST_Z[1]]), WRIST_RADIUS
            )
        )
        self._segments = [[self._add(cylinder) for _ in range(3)] for _ in HAND_SPEC]
        self._joints = [[self._add(sphere) for _ in range(4)] for _ in HAND_SPEC]

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    @property
    def is_3d_available(self) -> bool:
        """Faux si PyOpenGL manque (un message remplace la vue)."""
        return self._view is not None

    @property
    def uses_mesh_model(self) -> bool:
        """Vrai si le modèle maillé (Brunel) est affiché."""
        return self._rig is not None

    @property
    def fallback_reason(self) -> str:
        """Pourquoi le modèle maillé n'est pas utilisé (vide s'il l'est)."""
        return self._fallback_reason

    @property
    def pose(self) -> HandPose:
        """Pose affichée."""
        return self._pose

    def set_pose(self, pose: HandPose) -> None:
        """Affiche une pose."""
        self._pose = pose
        if self._view is None:
            return
        if self._rig is not None:
            for name, matrix in self._rig.part_transforms(pose).items():
                self._part_items[name].setTransform(pg.Transform3D(*matrix.ravel()))
        else:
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
        if self._view is None:
            return
        if self._rig is not None:
            self._view.setCameraPosition(
                distance=MESH_DISTANCE_FACTOR * self._mesh_size,
                elevation=MESH_ELEVATION,
                azimuth=MESH_AZIMUTH,
            )
            self._view.opts["center"] = QVector3D(*self._mesh_center)
        else:
            self._view.setCameraPosition(**PROCEDURAL_CAMERA)
            self._view.opts["center"] = QVector3D(*PROCEDURAL_CENTER)
        self._view.update()

    def apply_palette(self, palette: Palette) -> None:
        """Recolore la main et le fond."""
        if self._view is None:
            return
        self._view.setBackgroundColor(palette.plot_bg)
        color = _rgba(palette.hand)
        for item in self._items:
            item.setColor(color)
