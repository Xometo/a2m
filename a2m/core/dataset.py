"""Lecture et écriture des sessions étiquetées (CSV de référence + JSON voisin).

Format CSV :
    timestamp_s,ch1,...,chN,label,session_id,rep,valid

- `timestamp_s` est dérivé de l'index d'échantillon (`i / fs`).
- `valid` vaut 0 autour des changements de consigne (temps de réaction).
- Un fichier = une session ; les métadonnées sont dans `<session_id>.json`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from types import TracebackType
from typing import Any, TextIO

import numpy as np
import numpy.typing as npt
import pandas as pd

from a2m.core.protocol import BlockAnnotation

FORMAT_VERSION = 1
PARTIAL_SUFFIX = ".partial"


def csv_columns(channel_names: Sequence[str]) -> list[str]:
    """Colonnes du CSV de référence, dans l'ordre."""
    return ["timestamp_s", *channel_names, "label", "session_id", "rep", "valid"]


def new_session_id(now: datetime) -> str:
    """Identifiant de session horodaté, ex. `20261124_153012`."""
    return now.strftime("%Y%m%d_%H%M%S")


class SessionWriter:
    """Écrit une session au fil de l'eau, bloc par bloc.

    Les lignes vont d'abord dans `<id>.csv.partial` ; `finish()` le renomme
    en `<id>.csv` et écrit le JSON, `abort()` le supprime. Une session
    interrompue ne laisse donc jamais un CSV qui aurait l'air complet.
    """

    def __init__(
        self, directory: Path, session_id: str, fs: float, channel_names: Sequence[str]
    ) -> None:
        self.session_id = session_id
        self.fs = fs
        self.channel_names = list(channel_names)
        self.csv_path = Path(directory) / f"{session_id}.csv"
        self.json_path = self.csv_path.with_suffix(".json")
        self._partial_path = self.csv_path.with_name(self.csv_path.name + PARTIAL_SUFFIX)
        if self.csv_path.exists() or self.json_path.exists():
            raise FileExistsError(f"La session {session_id} existe déjà dans {directory}")
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO | None = self._partial_path.open("w", encoding="utf-8", newline="")
        self._fh.write(",".join(csv_columns(self.channel_names)) + "\n")
        self._n_samples = 0

    @property
    def n_samples(self) -> int:
        """Nombre d'échantillons écrits."""
        return self._n_samples

    @property
    def is_open(self) -> bool:
        """Vrai tant que ni `finish()` ni `abort()` n'a été appelé."""
        return self._fh is not None

    def write(self, data: npt.ArrayLike, annotation: BlockAnnotation) -> None:
        """Ajoute les `len(annotation)` premiers échantillons de `data`.

        L'annotation doit suivre exactement le dernier échantillon écrit.
        """
        if self._fh is None:
            raise RuntimeError("Session déjà fermée")
        n = len(annotation)
        block = np.asarray(data, dtype=np.float64)
        if block.ndim != 2 or block.shape[1] != len(self.channel_names) or len(block) < n:
            raise ValueError(
                f"Bloc de forme {block.shape} incompatible avec {n} échantillons "
                f"× {len(self.channel_names)} voies"
            )
        if annotation.start != self._n_samples:
            raise ValueError(
                f"Discontinuité : annotation à {annotation.start}, attendu {self._n_samples}"
            )
        lines = []
        for i in range(n):
            t = (annotation.start + i) / self.fs
            values = ",".join(f"{v:.7g}" for v in block[i])
            lines.append(
                f"{t:.6f},{values},{annotation.labels[i]},{self.session_id},"
                f"{annotation.reps[i]},{annotation.valid[i]}\n"
            )
        self._fh.write("".join(lines))
        self._n_samples += n

    def finish(self, metadata: Mapping[str, Any]) -> Path:
        """Finalise le CSV et écrit le JSON ; renvoie le chemin du CSV."""
        if self._fh is None:
            raise RuntimeError("Session déjà fermée")
        self._fh.close()
        self._fh = None
        self._partial_path.replace(self.csv_path)
        meta = {
            "format_version": FORMAT_VERSION,
            "session_id": self.session_id,
            "fs": self.fs,
            "n_channels": len(self.channel_names),
            "channel_names": self.channel_names,
            "columns": csv_columns(self.channel_names),
            "n_samples": self._n_samples,
            "duration_s": self._n_samples / self.fs,
            **metadata,
        }
        self.json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.csv_path

    def abort(self) -> None:
        """Abandonne la session : ferme et supprime le fichier partiel."""
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._partial_path.unlink(missing_ok=True)

    def __enter__(self) -> SessionWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        if self.is_open:
            self.abort()


def read_session(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Lit une session : tableau CSV et métadonnées JSON (vide si absent)."""
    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path, dtype={"label": str, "session_id": str})
    json_path = csv_path.with_suffix(".json")
    meta: dict[str, Any] = {}
    if json_path.exists():
        meta = json.loads(json_path.read_text(encoding="utf-8"))
    return df, meta
