"""Bibliothèque des sessions enregistrées : index, détails, notes, suppression (sans Qt).

- `list_sessions()` lit seulement les JSON (rapide) pour lister les sessions.
- `load_details()` lit le CSV d'une session pour les statistiques : durée par
  geste, répétitions, part d'échantillons valides, qualité de chaque voie,
  trous dans l'horodatage.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from a2m.core.dataset import PARTIAL_SUFFIX

WEAK_CHANNEL_RATIO = 0.1  # voie « faible » si son RMS < 10 % de la médiane des autres


@dataclass(frozen=True)
class SessionSummary:
    """Résumé d'une session, tiré de son JSON (ou du nom du fichier à défaut)."""

    session_id: str
    csv_path: Path
    created_at: datetime | None
    duration_s: float | None
    fs: float | None
    n_channels: int | None
    source: str
    notes: str
    gestures: tuple[str, ...]  # gestes demandés par le protocole
    reps: int | None  # tours du protocole
    metadata_error: str = ""  # JSON absent ou illisible

    @property
    def json_path(self) -> Path:
        """Fichier de métadonnées voisin."""
        return self.csv_path.with_suffix(".json")


@dataclass(frozen=True)
class LabelStats:
    """Statistiques d'une étiquette dans une session."""

    label: str
    n_reps: int  # tours distincts où l'étiquette apparaît (0 = repos initial seul)
    total_s: float
    valid_s: float


@dataclass(frozen=True)
class ChannelStats:
    """Qualité d'une voie sur les échantillons valides."""

    name: str
    rms: float
    std: float
    flat: bool  # signal constant : électrode débranchée ou voie morte
    weak: bool  # RMS très inférieur aux autres voies


@dataclass(frozen=True)
class Segment:
    """Suite d'échantillons consécutifs de même étiquette."""

    label: str
    start_s: float
    end_s: float


@dataclass
class SessionDetails:
    """Détails calculés depuis le CSV d'une session."""

    summary: SessionSummary
    n_samples: int
    fs: float
    duration_s: float
    valid_fraction: float
    gaps: int  # discontinuités de l'horodatage (échantillons perdus)
    labels: list[LabelStats]
    channels: list[ChannelStats]
    segments: list[Segment]
    time: npt.NDArray[np.float64] = field(repr=False)
    data: npt.NDArray[np.float64] = field(repr=False)  # (n, voies)

    def warnings(self) -> list[str]:
        """Problèmes de qualité à signaler, en clair."""
        out = [f"{c.name} : signal plat (électrode débranchée ?)" for c in self.channels if c.flat]
        out += [f"{c.name} : signal faible" for c in self.channels if c.weak and not c.flat]
        if self.gaps:
            out.append(f"{self.gaps} trou(s) dans l'horodatage (échantillons perdus)")
        return out


# ----------------------------------------------------------------------
# Index
# ----------------------------------------------------------------------


def _parse_date(value: Any, session_id: str) -> datetime | None:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            pass
    try:
        return datetime.strptime(session_id[-15:], "%Y%m%d_%H%M%S")
    except ValueError:
        return None


def _float_or_none(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def read_metadata(csv_path: Path) -> tuple[dict[str, Any], str]:
    """Métadonnées JSON voisines du CSV : (contenu, erreur éventuelle en clair)."""
    json_path = Path(csv_path).with_suffix(".json")
    if not json_path.exists():
        return {}, "métadonnées absentes"
    try:
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}, "métadonnées illisibles"
    if not isinstance(loaded, dict):
        return {}, "métadonnées invalides"
    return loaded, ""


def read_summary(csv_path: Path) -> SessionSummary:
    """Résumé d'une session depuis son JSON ; tolère un JSON absent ou invalide."""
    csv_path = Path(csv_path)
    session_id = csv_path.stem
    meta, error = read_metadata(csv_path)
    protocol = meta.get("protocol") if isinstance(meta.get("protocol"), dict) else {}
    gestures = protocol.get("gestures", [])
    reps = protocol.get("reps")
    return SessionSummary(
        session_id=str(meta.get("session_id", session_id)),
        csv_path=csv_path,
        created_at=_parse_date(meta.get("created_at", meta.get("date")), session_id),
        duration_s=_float_or_none(meta.get("duration_s")),
        fs=_float_or_none(meta.get("fs")),
        n_channels=meta.get("n_channels") if isinstance(meta.get("n_channels"), int) else None,
        source=str(meta.get("source", "")),
        notes=str(meta.get("notes", "")),
        gestures=tuple(str(g) for g in gestures) if isinstance(gestures, list) else (),
        reps=reps if isinstance(reps, int) else None,
        metadata_error=error,
    )


def list_sessions(directory: Path) -> list[SessionSummary]:
    """Sessions du dossier, de la plus récente à la plus ancienne (fichiers partiels ignorés)."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    summaries = [read_summary(p) for p in directory.glob("*.csv") if p.is_file()]
    summaries.sort(key=lambda s: (s.created_at or datetime.min, s.session_id), reverse=True)
    return summaries


# ----------------------------------------------------------------------
# Détails
# ----------------------------------------------------------------------


def label_segments(labels: npt.ArrayLike, time: npt.ArrayLike) -> list[Segment]:
    """Découpe une suite d'étiquettes en segments consécutifs de même valeur."""
    lab = np.asarray(labels, dtype=object)
    t = np.asarray(time, dtype=np.float64)
    if len(lab) == 0:
        return []
    change = np.flatnonzero(lab[1:] != lab[:-1]) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(lab)]])
    step = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    return [Segment(str(lab[s]), float(t[s]), float(t[e - 1]) + step) for s, e in zip(starts, ends)]


def channel_stats(data: npt.NDArray[np.float64], names: list[str]) -> list[ChannelStats]:
    """RMS (signal centré) et détection des voies plates ou faibles."""
    if len(data) == 0:
        return [ChannelStats(n, 0.0, 0.0, True, False) for n in names]
    centered = data - data.mean(axis=0)
    std = centered.std(axis=0)
    rms = np.sqrt((centered**2).mean(axis=0))
    scale = float(np.max(np.abs(data))) or 1.0
    flat = std <= 1e-9 * scale
    out = []
    for i, name in enumerate(names):
        others = np.delete(rms, i)
        others = others[others > 0]
        reference = float(np.median(others)) if len(others) else 0.0
        weak = bool(reference > 0 and rms[i] < WEAK_CHANNEL_RATIO * reference)
        out.append(ChannelStats(name, float(rms[i]), float(std[i]), bool(flat[i]), weak))
    return out


def load_details(summary: SessionSummary) -> SessionDetails:
    """Lit le CSV et calcule les statistiques de la session."""
    df = pd.read_csv(summary.csv_path, dtype={"label": str, "session_id": str})
    meta, _ = read_metadata(summary.csv_path)
    channel_cols = sorted(
        (c for c in df.columns if c.startswith("ch") and c[2:].isdigit()), key=lambda c: int(c[2:])
    )
    if not channel_cols or "timestamp_s" not in df.columns:
        raise ValueError(f"{summary.csv_path.name} : colonnes attendues absentes")
    time = df["timestamp_s"].to_numpy(dtype=np.float64)
    data = df[channel_cols].to_numpy(dtype=np.float64)
    fs = summary.fs or (1.0 / float(np.median(np.diff(time))) if len(time) > 1 else 0.0)
    valid = (
        df["valid"].to_numpy(dtype=bool) if "valid" in df.columns else np.ones(len(df), dtype=bool)
    )
    labels = df["label"].astype(str) if "label" in df.columns else pd.Series([""] * len(df))
    reps = df["rep"] if "rep" in df.columns else pd.Series([0] * len(df))

    expected = np.round(np.diff(time) * fs) if len(time) > 1 and fs else np.array([])
    gaps = int(np.count_nonzero(expected > 1))

    label_stats = []
    for label in dict.fromkeys(labels):  # ordre d'apparition
        mask = (labels == label).to_numpy()
        n_reps = int(reps[mask][reps[mask] > 0].nunique())
        label_stats.append(
            LabelStats(
                label=label,
                n_reps=n_reps,
                total_s=float(mask.sum() / fs) if fs else 0.0,
                valid_s=float((mask & valid).sum() / fs) if fs else 0.0,
            )
        )
    names = list(meta.get("channel_names", channel_cols))
    if len(names) != len(channel_cols):
        names = channel_cols
    return SessionDetails(
        summary=summary,
        n_samples=len(df),
        fs=fs,
        duration_s=len(df) / fs if fs else 0.0,
        valid_fraction=float(valid.mean()) if len(valid) else 0.0,
        gaps=gaps,
        labels=label_stats,
        channels=channel_stats(data[valid] if valid.any() else data, names),
        segments=label_segments(labels.to_numpy(), time),
        time=time,
        data=data,
    )


# ----------------------------------------------------------------------
# Modifications
# ----------------------------------------------------------------------


def update_notes(summary: SessionSummary, notes: str) -> SessionSummary:
    """Remplace les notes dans le JSON (écriture atomique) ; renvoie le résumé à jour."""
    json_path = summary.json_path
    meta: dict[str, Any] = {}
    if json_path.exists():
        loaded = json.loads(json_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"{json_path.name} : métadonnées invalides")
        meta = loaded
    meta["notes"] = notes.strip()
    tmp = json_path.with_name(json_path.name + ".tmp")
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(json_path)
    return read_summary(summary.csv_path)


def delete_session(summary: SessionSummary) -> None:
    """Supprime le CSV, le JSON et un éventuel fichier partiel de la session."""
    for path in (
        summary.csv_path,
        summary.json_path,
        summary.csv_path.with_name(summary.csv_path.name + PARTIAL_SUFFIX),
    ):
        path.unlink(missing_ok=True)
