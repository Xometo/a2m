"""Géométrie de la main virtuelle : squelette et cinématique directe (numpy, sans Qt).

Repère (main droite, paume face à la caméra) : x vers le pouce, z vers le
bout des doigts, -y côté paume. Unités arbitraires (≈ cm).

Chaque doigt part d'une base, avec une direction initiale `direction` et une
direction de flexion `bend` : chaque articulation fait tourner le segment
suivant de `angle_max × flexion` autour de l'axe direction × bend, ce qui
l'amène vers `bend` (vers la paume pour les doigts longs, vers le centre de
la paume pour le pouce).
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from a2m.core.mapping import FINGERS, HandPose

Vec = npt.NDArray[np.float64]


@dataclass(frozen=True)
class FingerSpec:
    """Description d'un doigt."""

    name: str
    base: tuple[float, float, float]
    direction: tuple[float, float, float]
    bend: tuple[float, float, float]
    lengths: tuple[float, float, float]  # phalanges (ou métacarpe + 2 phalanges du pouce)
    max_angles_deg: tuple[float, float, float]  # flexion complète de chaque articulation
    radius: float


_LONG_BEND = (0.0, -1.0, 0.0)
_UP = (0.0, 0.0, 1.0)

HAND_SPEC: tuple[FingerSpec, ...] = (
    FingerSpec("pouce", (3.4, -0.4, 1.8), (0.62, -0.35, 0.70), (-0.75, -0.6, 0.1),
               (3.0, 2.6, 2.2), (30.0, 45.0, 65.0), 0.95),
    FingerSpec("index", (2.7, 0.0, 9.0), _UP, _LONG_BEND,
               (3.9, 2.3, 1.8), (85.0, 100.0, 70.0), 0.82),
    FingerSpec("majeur", (0.9, 0.0, 9.3), _UP, _LONG_BEND,
               (4.3, 2.7, 1.9), (85.0, 100.0, 70.0), 0.86),
    FingerSpec("annulaire", (-0.9, 0.0, 9.0), _UP, _LONG_BEND,
               (4.0, 2.6, 1.9), (85.0, 100.0, 70.0), 0.80),
    FingerSpec("auriculaire", (-2.7, 0.0, 8.5), _UP, _LONG_BEND,
               (3.2, 1.9, 1.7), (85.0, 100.0, 70.0), 0.70),
)  # fmt: skip

# Paume : ellipsoïde (demi-axes largeur, épaisseur, hauteur) ; poignet : cylindre.
PALM_CENTER: tuple[float, float, float] = (0.0, 0.0, 4.4)
PALM_RADII: tuple[float, float, float] = (4.0, 1.4, 5.2)
WRIST_RADIUS = 2.6
WRIST_Z: tuple[float, float] = (-5.0, 1.0)  # bas et haut du cylindre

assert tuple(f.name for f in HAND_SPEC) == FINGERS


def _unit(v: Vec) -> Vec:
    return v / np.linalg.norm(v)


def rotate(v: Vec, axis: Vec, angle_rad: float) -> Vec:
    """Rotation de `v` autour de l'axe unitaire `axis` (formule de Rodrigues)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return v * c + np.cross(axis, v) * s + axis * np.dot(axis, v) * (1.0 - c)


def finger_points(spec: FingerSpec, flexion: float) -> Vec:
    """Positions des 4 articulations (base → bout) pour une flexion 0..1."""
    if not 0.0 <= flexion <= 1.0:
        raise ValueError(f"Flexion hors de [0, 1] : {flexion}")
    direction = _unit(np.asarray(spec.direction, dtype=np.float64))
    bend = np.asarray(spec.bend, dtype=np.float64)
    axis = _unit(np.cross(direction, bend))
    points = [np.asarray(spec.base, dtype=np.float64)]
    for length, angle in zip(spec.lengths, spec.max_angles_deg):
        direction = rotate(direction, axis, np.radians(angle) * flexion)
        points.append(points[-1] + length * direction)
    return np.array(points)


def hand_points(pose: HandPose) -> dict[str, Vec]:
    """Articulations de chaque doigt pour une pose."""
    return {spec.name: finger_points(spec, f) for spec, f in zip(HAND_SPEC, pose.flexion)}
