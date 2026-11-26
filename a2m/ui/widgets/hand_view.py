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
from PyQt6.QtCore import QObject, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QSurfaceFormat, QVector3D
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from a2m.core.mapping import HandPose
from a2m.ui.hand_asset import HandRig, LoadedHand, load_hand_model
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
MESH_DISTANCE_FACTOR = (
    1.1  # distance caméra / plus grande dimension, vue au moins aussi haute que large
)


def fit_distance(base_distance: float, fov_deg: float, width: int, height: int) -> float:
    """Distance de caméra pour que la main tienne entière dans la vue.

    pyqtgraph applique l'angle de vue `fov` à la largeur : dans une vue plus
    large que haute, l'angle vertical est plus étroit et la main, plus haute
    que large, dépasserait. `base_distance` est la distance qui convient à une
    vue carrée ; elle est allongée selon l'angle le plus étroit.
    """
    if width <= 0 or height <= 0:
        return base_distance
    half_h = math.radians(fov_deg) / 2
    half_v = math.atan(math.tan(half_h) * height / width)
    return base_distance * math.tan(half_h) / math.tan(min(half_h, half_v))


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


def _mesh_data(vertices: np.ndarray, faces: np.ndarray, normals: np.ndarray) -> "gl.MeshData":
    """MeshData avec normales précalculées.

    pyqtgraph calcule sinon les normales avec une boucle Python sur chaque sommet
    (plusieurs secondes pour 450 000 triangles, interface figée).
    """
    meshdata = gl.MeshData(vertexes=vertices, faces=faces)
    meshdata._vertexNormals = normals  # cache interne de MeshData
    return meshdata


class HandView(QWidget):
    """Vue 3D de la main ; la souris permet de tourner autour."""

    def __init__(
        self,
        palette: Palette,
        model_path: Path | None = None,
        model: LoadedHand | None = None,
        deferred: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        """
        Parameters
        ----------
        model:
            Modèle déjà chargé (par exemple dans un autre fil, voir `load_hand_model`).
            À défaut, `model_path` est chargé ici.
        deferred:
            Crée seulement la vue OpenGL, vide ; le modèle viendra par `set_model()`.
            La vue doit exister avant le premier affichage de la fenêtre : ajouter une
            première vue OpenGL à une fenêtre déjà affichée oblige Windows à recréer
            la fenêtre (elle disparaît puis réapparaît).
        """
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._pose = HandPose.uniform(0.0)
        self._palette = palette
        self._view = None
        self._rig: HandRig | None = None
        self._normals: list = []
        self._fallback_reason = "chargement en cours"
        self._fitted = 0.0  # dernière distance de caméra ajustée automatiquement
        self._loaded = False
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
        self.apply_palette(palette)
        if not deferred:
            self.set_model(model if model is not None else load_hand_model(model_path))

    def set_model(self, model: LoadedHand) -> None:
        """Construit la main (maillée, ou procédurale si le modèle manque) ; une seule fois."""
        if self._loaded:
            return
        self._loaded = True
        self._rig = model.rig
        self._normals = model.normals
        self._fallback_reason = model.reason
        if self._view is None:
            return
        if self._rig is not None:
            self._build_mesh(self._rig)
        else:
            self._build_procedural()
        self.reset_camera()
        self.apply_palette(self._palette)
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
            p.name: self._add(_mesh_data(p.vertices, p.faces, n))
            for p, n in zip(rig.parts, self._normals)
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
    def is_loaded(self) -> bool:
        """Vrai une fois le modèle construit (voir `deferred`)."""
        return self._loaded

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
        if self._view is None or not self._loaded:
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

    def _base_distance(self) -> float:
        if self._rig is not None:
            return MESH_DISTANCE_FACTOR * self._mesh_size
        return float(PROCEDURAL_CAMERA["distance"])

    def fitted_distance(self) -> float:
        """Distance de caméra qui montre toute la main dans la taille actuelle de la vue."""
        if self._view is None:
            return 0.0
        return fit_distance(
            self._base_distance(),
            float(self._view.opts["fov"]),
            self._view.width(),
            self._view.height(),
        )

    def reset_camera(self) -> None:
        """Remet la caméra dans sa position initiale, main entière visible."""
        if self._view is None or not self._loaded:
            return
        self._fitted = self.fitted_distance()
        if self._rig is not None:
            self._view.setCameraPosition(
                distance=self._fitted, elevation=MESH_ELEVATION, azimuth=MESH_AZIMUTH
            )
            self._view.opts["center"] = QVector3D(*self._mesh_center)
        else:
            self._view.setCameraPosition(
                distance=self._fitted,
                elevation=PROCEDURAL_CAMERA["elevation"],
                azimuth=PROCEDURAL_CAMERA["azimuth"],
            )
            self._view.opts["center"] = QVector3D(*PROCEDURAL_CENTER)
        self._view.update()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        """Réajuste le recul de la caméra à la nouvelle forme de la vue.

        Seulement si l'utilisateur n'a pas zoomé lui-même (la rotation est gardée).
        """
        super().resizeEvent(event)
        if self._view is None or not self._loaded:
            return
        if abs(self._view.opts["distance"] - self._fitted) < 1e-6 * max(1.0, self._fitted):
            self._fitted = self.fitted_distance()
            self._view.opts["distance"] = self._fitted
            self._view.update()

    def apply_palette(self, palette: Palette) -> None:
        """Recolore la main et le fond."""
        self._palette = palette
        if self._view is None:
            return
        self._view.setBackgroundColor(palette.plot_bg)
        color = _rgba(palette.hand)
        for item in self._items:
            item.setColor(color)


class HandLoader(QThread):
    """Charge le modèle de main hors du fil principal ; émet `loaded(LoadedHand)`.

    Seule la lecture du fichier et le calcul des normales se font ici : les
    objets OpenGL sont créés ensuite dans le fil principal (`HandView(model=...)`).
    """

    loaded = pyqtSignal(object)  # LoadedHand

    def __init__(self, model_path: Path | None, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._path = model_path

    def run(self) -> None:
        """Charge et émet le résultat (jamais d'exception : la raison est dans LoadedHand)."""
        try:
            model = load_hand_model(self._path)
        except Exception as exc:  # garde-fou : le fil ne doit pas mourir en silence
            model = LoadedHand(None, [], f"chargement impossible ({exc})")
        self.loaded.emit(model)
