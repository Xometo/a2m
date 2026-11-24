"""Modèle 3D articulé de la main : préparation depuis un STL assemblé et cinématique.

Sans Qt (numpy et scipy) pour être testable.

Préparation (une fois, par `scripts/fetch_hand_model.py`) :
1. lecture du STL assemblé de la Brunel Hand (Open Bionics), main tendue ;
2. découpage en coques (composantes connexes) ;
3. repérage par la géométrie : paume (plus grosse coque), quatre doigts
   (coques allongées vers +y), pouce (coque la plus excentrée en -x) ; les
   pièces cachées (moteurs, tendons, vis) sont ignorées ;
4. chaque doigt, moulé d'une seule pièce, est coupé à son encoche
   (rétrécissement de l'épaisseur côté paume) en phalanges proximale et distale ;
5. passage dans le repère de l'application (cm, z vers le bout des doigts,
   -y côté paume, x vers le pouce) et enregistrement en `.npz`.

Exécution : `HandRig.part_transforms(pose)` donne la matrice 4×4 de chaque
pièce pour une `HandPose` (0 = tendu, 1 = fléchi).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from a2m.core.mapping import FINGERS, HandPose

Array = npt.NDArray[np.float64]

FORMAT_VERSION = 1
LONG_FINGERS: tuple[str, ...] = FINGERS[1:]  # index → auriculaire
# Repère Brunel (mm) → application (cm) : x_app = -x, y_app = z, z_app = y.
BRUNEL_TO_APP = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]) * 0.1

# Flexion complète de chaque articulation (degrés).
MCP_MAX_DEG = 80.0  # base du doigt
PIP_MAX_DEG = 95.0  # milieu du doigt (encoche)
THUMB_MAX_DEG = 70.0


# ----------------------------------------------------------------------
# Lecture STL et découpage
# ----------------------------------------------------------------------


def read_stl(path: Path) -> npt.NDArray[np.float32]:
    """Lit un STL binaire ou ASCII ; renvoie les triangles (n, 3, 3)."""
    raw = Path(path).read_bytes()
    if raw[:5].lower() == b"solid" and b"facet" in raw[:1024]:
        coords = [
            [float(x) for x in line.split()[1:4]]
            for line in raw.decode("ascii", errors="ignore").splitlines()
            if line.strip().startswith("vertex")
        ]
        return np.asarray(coords, dtype=np.float32).reshape(-1, 3, 3)
    if len(raw) < 84:
        raise ValueError(f"{path} : fichier STL trop court")
    n = int(np.frombuffer(raw, dtype="<u4", count=1, offset=80)[0])
    record = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    if len(raw) < 84 + n * record.itemsize:
        raise ValueError(f"{path} : STL binaire tronqué")
    return np.frombuffer(raw, dtype=record, count=n, offset=84)["v"].copy()


def weld(tri: npt.ArrayLike, tol: float = 1e-3) -> tuple[Array, npt.NDArray[np.int64]]:
    """Fusionne les sommets proches : renvoie (sommets uniques, faces indexées)."""
    t = np.asarray(tri, dtype=np.float64)
    keys = np.round(t.reshape(-1, 3) / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    vertices = t.reshape(-1, 3)[first]
    return vertices, inverse.reshape(-1, 3)


def component_labels(faces: npt.NDArray[np.int64], n_vertices: int) -> npt.NDArray[np.int64]:
    """Numéro de coque (composante connexe) de chaque triangle."""
    rows = np.concatenate([faces[:, 0], faces[:, 1]])
    cols = np.concatenate([faces[:, 1], faces[:, 2]])
    graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_vertices, n_vertices))
    _, labels = connected_components(graph, directed=False)
    return labels[faces[:, 0]]


# ----------------------------------------------------------------------
# Modèle articulé
# ----------------------------------------------------------------------


@dataclass
class RigPart:
    """Pièce rigide : maillage au repos et articulation éventuelle.

    La pièce tourne de `max_deg × flexion(finger)` autour de l'axe `axis`
    passant par `pivot`, puis suit la transformation de `parent`.
    """

    name: str
    vertices: npt.NDArray[np.float32]  # (n, 3), repère application, pose tendue
    faces: npt.NDArray[np.int32]  # (m, 3)
    finger: str | None = None
    parent: str | None = None
    pivot: Array = field(default_factory=lambda: np.zeros(3))
    axis: Array = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    max_deg: float = 0.0


def rotation_about(pivot: Array, axis: Array, angle_rad: float) -> Array:
    """Matrice 4×4 de rotation d'angle `angle_rad` autour d'un axe passant par `pivot`."""
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    r = np.eye(3) + np.sin(angle_rad) * k + (1.0 - np.cos(angle_rad)) * (k @ k)
    m = np.eye(4)
    m[:3, :3] = r
    m[:3, 3] = pivot - r @ pivot
    return m


class HandRig:
    """Ensemble de pièces articulées formant une main."""

    def __init__(self, parts: list[RigPart], source: str = "") -> None:
        names = [p.name for p in parts]
        if len(set(names)) != len(names):
            raise ValueError("Noms de pièces en double")
        for p in parts:
            if p.parent is not None and p.parent not in names[: names.index(p.name)]:
                raise ValueError(f"{p.name} : parent {p.parent!r} absent ou placé après")
            if p.finger is not None and p.finger not in FINGERS:
                raise ValueError(f"{p.name} : doigt inconnu {p.finger!r}")
        self.parts = parts
        self.source = source

    @property
    def n_triangles(self) -> int:
        """Nombre total de triangles."""
        return sum(len(p.faces) for p in self.parts)

    def part_transforms(self, pose: HandPose) -> dict[str, Array]:
        """Matrice 4×4 (repos → pose) de chaque pièce."""
        flexion = pose.to_dict()
        out: dict[str, Array] = {}
        for p in self.parts:
            m = np.eye(4)
            if p.finger is not None and p.max_deg:
                m = rotation_about(p.pivot, p.axis, np.radians(p.max_deg * flexion[p.finger]))
            if p.parent is not None:
                m = out[p.parent] @ m
            out[p.name] = m
        return out

    def save(self, path: Path) -> None:
        """Enregistre le modèle en `.npz` (compressé)."""
        arrays: dict[str, npt.NDArray] = {
            "format_version": np.array(FORMAT_VERSION),
            "source": np.array(self.source),
            "names": np.array([p.name for p in self.parts]),
            "fingers": np.array([p.finger or "" for p in self.parts]),
            "parents": np.array([p.parent or "" for p in self.parts]),
            "pivots": np.array([p.pivot for p in self.parts]),
            "axes": np.array([p.axis for p in self.parts]),
            "max_deg": np.array([p.max_deg for p in self.parts]),
        }
        for i, p in enumerate(self.parts):
            arrays[f"v{i}"] = p.vertices.astype(np.float32)
            arrays[f"f{i}"] = p.faces.astype(np.int32)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> HandRig:
        """Charge un modèle `.npz` ; lève ValueError s'il est invalide."""
        try:
            with np.load(path, allow_pickle=False) as data:
                if int(data["format_version"]) != FORMAT_VERSION:
                    raise ValueError(f"version {int(data['format_version'])} non prise en charge")
                parts = [
                    RigPart(
                        name=str(name),
                        vertices=data[f"v{i}"],
                        faces=data[f"f{i}"],
                        finger=str(data["fingers"][i]) or None,
                        parent=str(data["parents"][i]) or None,
                        pivot=data["pivots"][i].astype(np.float64),
                        axis=data["axes"][i].astype(np.float64),
                        max_deg=float(data["max_deg"][i]),
                    )
                    for i, name in enumerate(data["names"])
                ]
                source = str(data["source"])
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError(f"{Path(path).name} : modèle de main invalide ({exc})") from exc
        return cls(parts, source)


# ----------------------------------------------------------------------
# Préparation de la Brunel Hand
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class FingerFrame:
    """Repère d'un doigt tendu (repère source)."""

    base: Array  # point de l'axe au pied du doigt
    axis: Array  # vers le bout du doigt
    dorsal: Array  # perpendiculaire à l'axe, côté dos de la main
    length: float


def finger_frame(vertices: Array, dorsal_hint: Array, palm_center: Array) -> FingerFrame:
    """Axe principal (ACP) d'un doigt tendu, orienté de la paume vers le bout."""
    center = vertices.mean(axis=0)
    _, _, vt = np.linalg.svd(vertices - center, full_matrices=False)
    axis = vt[0]
    if np.dot(axis, center - palm_center) < 0:
        axis = -axis
    t = (vertices - center) @ axis
    dorsal = dorsal_hint - np.dot(dorsal_hint, axis) * axis
    dorsal /= np.linalg.norm(dorsal)
    return FingerFrame(center + t.min() * axis, axis, dorsal, float(t.max() - t.min()))


def find_notch(
    vertices: Array,
    frame: FingerFrame,
    search: tuple[float, float] = (0.3, 0.65),
    n_steps: int = 80,
    window_frac: float = 0.04,
) -> tuple[float, Array]:
    """Trouve l'encoche : position le long du doigt où l'épaisseur est minimale.

    L'épaisseur est mesurée dans une fenêtre glissante (≈ 3 mm pour un doigt
    de 80 mm) : des tranches trop fines pourraient ne contenir qu'un côté de
    la section (axe légèrement incliné) et paraître d'épaisseur nulle.
    Renvoie (abscisse depuis la base, pivot) ; le pivot est au milieu de la
    matière restante dans l'encoche.
    """
    rel = vertices - frame.base
    t = rel @ frame.axis
    h = rel @ frame.dorsal
    half = window_frac * frame.length / 2
    best: tuple[float, float, float, float] | None = None  # (épaisseur, t, hmin, hmax)
    for center in np.linspace(search[0] * frame.length, search[1] * frame.length, n_steps):
        sel = h[np.abs(t - center) <= half]
        if len(sel) < 3:
            continue
        thickness = float(sel.max() - sel.min())
        if best is None or thickness < best[0]:
            best = (thickness, float(center), float(sel.min()), float(sel.max()))
    if best is None:
        raise ValueError("Encoche introuvable")
    _, t_notch, h_min, h_max = best
    pivot = frame.base + t_notch * frame.axis + (h_min + h_max) / 2 * frame.dorsal
    return t_notch, pivot


def _to_app(points: Array) -> Array:
    """Points du repère Brunel (mm) vers l'application (cm)."""
    return np.asarray(points, dtype=np.float64) @ BRUNEL_TO_APP.T


def _dir_to_app(direction: Array) -> Array:
    """Direction unitaire du repère Brunel vers l'application (sans changement d'échelle)."""
    d = _to_app(direction)
    return d / np.linalg.norm(d)


def _mesh(tri: Array) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int32]]:
    vertices, faces = weld(tri)
    return _to_app(vertices).astype(np.float32), faces.astype(np.int32)


def _bend_axis(direction: Array, bend: Array) -> Array:
    axis = np.cross(direction, bend)
    return axis / np.linalg.norm(axis)


def build_brunel_rig(tri: npt.ArrayLike, source: str = "") -> HandRig:
    """Découpe le STL assemblé de la Brunel Hand (main droite tendue) en modèle articulé."""
    tri = np.asarray(tri, dtype=np.float64)
    vertices, faces = weld(tri)
    labels = component_labels(faces, len(vertices))
    comps = [np.flatnonzero(labels == k) for k in np.unique(labels)]
    comps.sort(key=len, reverse=True)
    if len(comps) < 6:
        raise ValueError("Pas assez de pièces dans le modèle assemblé")

    palm_idx = comps[0]
    palm_v = tri[palm_idx].reshape(-1, 3)
    palm_lo, palm_hi = palm_v.min(0), palm_v.max(0)

    def stats(idx: npt.NDArray[np.int64]) -> tuple[Array, Array, Array]:
        v = tri[idx].reshape(-1, 3)
        return v.min(0), v.max(0), v.mean(0)

    big = [c for c in comps[1:] if len(c) > 0.02 * len(palm_idx)]
    fingers = []
    thumb = None
    for c in big:
        lo, hi, mean = stats(c)
        size = hi - lo
        if size[1] > 2.5 * size[0] and lo[1] > palm_hi[1] - 15.0:  # allongé vers +y, au-delà
            fingers.append(c)
        elif hi[0] < palm_lo[0] + 10.0 and (thumb is None or mean[0] < stats(thumb)[2][0]):
            thumb = c
    if len(fingers) != 4 or thumb is None:
        raise ValueError(f"Pièces non reconnues : {len(fingers)} doigts, pouce {thumb is not None}")
    fingers.sort(key=lambda c: stats(c)[2][0])  # x croissant : index (côté pouce) → auriculaire

    dorsal_src = np.array([0.0, 0.0, 1.0])  # côté dos dans le repère Brunel
    palm_src = -dorsal_src
    parts: list[RigPart] = []
    pv, pf = _mesh(tri[palm_idx])
    parts.append(RigPart("paume", pv, pf))
    # Paume intérieure : 2e coque, logée dans la paume et assez grosse (les
    # moteurs, tendons et vis, plus petits, restent cachés et sont ignorés).
    inner = comps[1]
    lo, hi, _ = stats(inner)
    is_finger_or_thumb = inner is thumb or any(inner is f for f in fingers)
    inside = np.all(lo >= palm_lo - 5.0) and np.all(hi <= palm_hi + 5.0)
    if not is_finger_or_thumb and inside and len(inner) > 0.2 * len(palm_idx):
        v_, f_ = _mesh(tri[inner])
        parts.append(RigPart("paume_interieure", v_, f_))

    for name, c in zip(LONG_FINGERS, fingers):
        ftri = tri[c]
        fv = ftri.reshape(-1, 3)
        frame = finger_frame(fv, dorsal_src, palm_v.mean(0))
        t_notch, pip = find_notch(fv, frame)
        centroid_t = (ftri.mean(axis=1) - frame.base) @ frame.axis
        axis_app = _dir_to_app(_bend_axis(frame.axis, palm_src))
        for seg, mask, pivot, parent, max_deg in (
            ("proximale", centroid_t < t_notch, frame.base, None, MCP_MAX_DEG),
            ("distale", centroid_t >= t_notch, pip, f"{name}_proximale", PIP_MAX_DEG),
        ):
            v_, f_ = _mesh(ftri[mask])
            parts.append(
                RigPart(
                    f"{name}_{seg}",
                    v_,
                    f_,
                    finger=name,
                    parent=parent,
                    pivot=_to_app(pivot),
                    axis=axis_app,
                    max_deg=max_deg,
                )
            )

    ttri = tri[thumb]
    tv = ttri.reshape(-1, 3)
    palm_center = palm_v.mean(0)
    # Base du pouce : ses sommets les plus proches de la paume (bord -x de la paume).
    near = tv[tv[:, 0] >= np.percentile(tv[:, 0], 95)]
    thumb_base = near.mean(0)
    tip = tv[np.argmin(tv[:, 0])]
    direction = (tip - thumb_base) / np.linalg.norm(tip - thumb_base)
    toward_palm = palm_center - thumb_base
    toward_palm[2] = 0.0
    bend = 0.6 * toward_palm / np.linalg.norm(toward_palm) + 0.8 * palm_src
    v_, f_ = _mesh(ttri)
    parts.append(
        RigPart(
            "pouce",
            v_,
            f_,
            finger="pouce",
            pivot=_to_app(thumb_base),
            axis=_dir_to_app(_bend_axis(direction, bend)),
            max_deg=THUMB_MAX_DEG,
        )
    )
    return HandRig(parts, source)


def vertex_normals(vertices: npt.ArrayLike, faces: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Normales des sommets (moyenne des normales des faces, pondérée par leur aire).

    Calcul vectorisé : pyqtgraph le fait avec une boucle Python sur chaque
    sommet, ce qui prend plusieurs secondes pour une main de 450 000 triangles.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    face_n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])  # norme = 2 × aire
    normals = np.zeros_like(v)
    for corner in range(3):
        np.add.at(normals, f[:, corner], face_n)
    length = np.linalg.norm(normals, axis=1, keepdims=True)
    np.divide(normals, length, out=normals, where=length > 0)
    return normals.astype(np.float32)


@dataclass
class LoadedHand:
    """Modèle de main prêt à afficher (ou raison de son absence)."""

    rig: HandRig | None
    normals: list[npt.NDArray[np.float32]]  # une entrée par pièce, même ordre que rig.parts
    reason: str = ""  # vide si le modèle est chargé


def load_hand_model(path: Path | None) -> LoadedHand:
    """Charge le modèle et précalcule ses normales (sans Qt : utilisable hors du fil principal)."""
    if path is None:
        return LoadedHand(None, [], "aucun modèle configuré")
    path = Path(path)
    if not path.exists():
        return LoadedHand(None, [], f"{path} absent (lancer scripts/fetch_hand_model.py)")
    try:
        rig = HandRig.load(path)
    except ValueError as exc:
        return LoadedHand(None, [], str(exc))
    return LoadedHand(rig, [vertex_normals(p.vertices, p.faces) for p in rig.parts])
