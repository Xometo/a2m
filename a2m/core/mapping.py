"""Mapping geste → position des cinq doigts, sauvegardé en JSON.

Chaque doigt a une flexion entre 0 (tendu) et 1 (complètement fléchi).
C'est la consigne qui sera envoyée aux 5 moteurs de doigts de l'ESP32.

Format JSON :
    {
      "format_version": 1,
      "fingers": ["pouce", "index", "majeur", "annulaire", "auriculaire"],
      "gestures": {"main_fermee": {"pouce": 1.0, "index": 1.0, ...}, ...}
    }
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORMAT_VERSION = 1
FINGERS: tuple[str, ...] = ("pouce", "index", "majeur", "annulaire", "auriculaire")


@dataclass(frozen=True)
class HandPose:
    """Flexion des cinq doigts (0 = tendu, 1 = fléchi), dans l'ordre de `FINGERS`."""

    flexion: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.flexion) != len(FINGERS):
            raise ValueError(f"{len(FINGERS)} valeurs attendues, {len(self.flexion)} reçues")
        for finger, value in zip(FINGERS, self.flexion):
            if not isinstance(value, int | float) or isinstance(value, bool):
                raise ValueError(f"{finger} : valeur non numérique {value!r}")
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{finger} : {value!r} hors de l'intervalle [0, 1]")
        object.__setattr__(self, "flexion", tuple(float(v) for v in self.flexion))

    @classmethod
    def uniform(cls, value: float) -> HandPose:
        """Même flexion pour les cinq doigts."""
        return cls((value,) * len(FINGERS))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HandPose:
        """Construit une pose depuis `{doigt: flexion}` (les cinq doigts, sans extra)."""
        missing = [f for f in FINGERS if f not in data]
        extra = [k for k in data if k not in FINGERS]
        if missing or extra:
            raise ValueError(f"Doigts manquants {missing} ou inconnus {extra}")
        return cls(tuple(data[f] for f in FINGERS))

    def to_dict(self) -> dict[str, float]:
        """Représentation `{doigt: flexion}`."""
        return dict(zip(FINGERS, self.flexion))

    def with_finger(self, finger: str, value: float) -> HandPose:
        """Copie de la pose avec un doigt modifié."""
        index = FINGERS.index(finger)
        values = list(self.flexion)
        values[index] = value
        return HandPose(tuple(values))


def step_pose(current: HandPose, target: HandPose, max_delta: float) -> HandPose:
    """Avance chaque doigt vers la cible d'au plus `max_delta` (vitesse limitée des moteurs).

    `max_delta` = durée écoulée / durée d'une course complète (0 → 1) ;
    une valeur ≥ 1 rejoint la cible d'un coup.
    """
    if max_delta < 0:
        raise ValueError("max_delta doit être positif")
    values = []
    for c, t in zip(current.flexion, target.flexion, strict=True):
        if abs(t - c) <= max_delta:
            values.append(t)  # cible atteinte : valeur exacte, sans erreur d'arrondi
        else:
            values.append(c + max_delta if t > c else c - max_delta)
    return HandPose(tuple(values))


def default_poses() -> dict[str, HandPose]:
    """Poses par défaut des gestes du projet."""
    return {
        "repos": HandPose((0.2, 0.25, 0.3, 0.35, 0.4)),  # main détendue, légèrement fléchie
        "main_ouverte": HandPose.uniform(0.0),
        "main_fermee": HandPose.uniform(1.0),
        "pince": HandPose((1.0, 1.0, 0.0, 0.0, 0.0)),
        "pointer": HandPose((1.0, 0.0, 1.0, 1.0, 1.0)),
    }


class GestureMapping:
    """Association étiquette de geste → `HandPose`.

    Les gestes sans pose définie (ex. un nouveau geste) reçoivent la pose
    par défaut si elle existe, sinon la main ouverte.
    """

    def __init__(self, poses: Mapping[str, HandPose] | None = None) -> None:
        self._poses: dict[str, HandPose] = dict(default_poses() if poses is None else poses)
        for label in self._poses:
            _check_label(label)

    @property
    def labels(self) -> list[str]:
        """Gestes ayant une pose définie, dans l'ordre d'insertion."""
        return list(self._poses)

    def pose_for(self, label: str) -> HandPose:
        """Pose associée au geste."""
        if label in self._poses:
            return self._poses[label]
        return default_poses().get(label, HandPose.uniform(0.0))

    def set_pose(self, label: str, pose: HandPose) -> None:
        """Définit la pose d'un geste."""
        _check_label(label)
        self._poses[label] = pose

    def remove(self, label: str) -> None:
        """Retire un geste du mapping (sans effet s'il n'y est pas)."""
        self._poses.pop(label, None)

    def reset(self, label: str) -> None:
        """Rétablit la pose par défaut d'un geste."""
        self.set_pose(label, default_poses().get(label, HandPose.uniform(0.0)))

    def ensure(self, labels: Iterable[str]) -> GestureMapping:
        """Copie qui contient au moins `labels` (poses par défaut pour les absents)."""
        poses = dict(self._poses)
        for label in labels:
            poses.setdefault(label, self.pose_for(label))
        return GestureMapping(poses)

    def copy(self) -> GestureMapping:
        """Copie indépendante."""
        return GestureMapping(self._poses)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, GestureMapping) and self._poses == other._poses

    def to_dict(self) -> dict[str, Any]:
        """Représentation sérialisable en JSON."""
        return {
            "format_version": FORMAT_VERSION,
            "fingers": list(FINGERS),
            "gestures": {label: pose.to_dict() for label, pose in self._poses.items()},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GestureMapping:
        """Valide et construit un mapping ; lève ValueError si le contenu est invalide."""
        if data.get("format_version") != FORMAT_VERSION:
            raise ValueError(
                f"Version de format non prise en charge : {data.get('format_version')}"
            )
        if list(data.get("fingers", [])) != list(FINGERS):
            raise ValueError(f"Doigts attendus {list(FINGERS)}, reçus {data.get('fingers')}")
        gestures = data.get("gestures")
        if not isinstance(gestures, Mapping):
            raise ValueError("Champ « gestures » absent ou invalide")
        poses: dict[str, HandPose] = {}
        for label, values in gestures.items():
            if not isinstance(values, Mapping):
                raise ValueError(f"{label} : objet {{doigt: flexion}} attendu")
            try:
                poses[label] = HandPose.from_dict(values)
            except ValueError as exc:
                raise ValueError(f"{label} : {exc}") from exc
        return cls(poses)


def make_label(name: str) -> str:
    """Étiquette CSV d'un nom de geste : minuscules, mots reliés par « _ ».

    Les accents sont gardés (« Pouce levé » → « pouce_levé ») : le libellé
    affiché se déduit de l'étiquette. Lève ValueError si le nom est vide.
    """
    text = unicodedata.normalize("NFC", name).strip().lower()
    label = re.sub(r"[^\w]+", "_", text).strip("_")
    if not label:
        raise ValueError("Nom de geste vide.")
    return label


def gesture_list(
    builtin: Sequence[str], mapping: GestureMapping, rest_label: str = "repos"
) -> list[str]:
    """Gestes à proposer : ceux de la configuration, puis ceux créés dans le mapping.

    Le repos n'en fait pas partie (il vient des pauses du protocole).
    """
    out = [g for g in dict.fromkeys(builtin) if g != rest_label]
    out += [g for g in mapping.labels if g not in out and g != rest_label]
    return out


def _check_label(label: str) -> None:
    if not isinstance(label, str) or not label.strip():
        raise ValueError(f"Étiquette de geste invalide : {label!r}")


def load_mapping(path: Path, labels: Sequence[str] = ()) -> GestureMapping:
    """Charge le mapping ; valeurs par défaut si le fichier n'existe pas.

    Les gestes de `labels` absents du fichier reçoivent leur pose par défaut.
    Lève ValueError si le fichier existe mais est invalide.
    """
    path = Path(path)
    if not path.exists():
        return GestureMapping().ensure(labels)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path.name} : JSON invalide ({exc})") from exc
    if not isinstance(data, Mapping):
        raise ValueError(f"{path.name} : objet JSON attendu")
    return GestureMapping.from_dict(data).ensure(labels)


def save_mapping(mapping: GestureMapping, path: Path) -> None:
    """Écrit le mapping (création du dossier si besoin, écriture atomique)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(mapping.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)
