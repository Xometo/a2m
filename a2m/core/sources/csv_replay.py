"""Source de rejeu à partir d'un fichier CSV de session enregistrée."""

import json
import time
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from a2m.core.sources.base import DataSource


class CsvReplaySource(DataSource):
    """Rejoue un fichier CSV enregistré au format de référence A2M.

    Le CSV doit contenir au minimum la colonne `timestamp_s` et au moins
    une colonne `ch1`.  Les métadonnées (fs, source…) sont lues depuis le
    fichier JSON voisin de même nom si présent ; sinon `fs` est déduit des
    horodatages.

    `read()` bloque pour maintenir la cadence d'origine divisée par
    `replay_speed`.  Avec `loop=True`, le fichier recommence à zéro une fois
    arrivé à la fin ; sans boucle, `StopIteration` est levé.
    """

    def __init__(
        self,
        path: str | Path,
        replay_speed: float = 1.0,
        loop: bool = False,
    ) -> None:
        """
        Parameters
        ----------
        path:
            Chemin vers le fichier CSV de session.
        replay_speed:
            Facteur d'accélération (1.0 = temps réel, 100.0 = 100× plus vite).
        loop:
            Si True, recommence depuis le début à chaque fin de fichier.
        """
        self._path = Path(path)
        self._replay_speed = replay_speed
        self._loop = loop

        self._is_running: bool = False
        self._cursor: int = 0
        self._total_served: int = 0
        self._start_time: float = 0.0

        self._data, self._fs_value = self._load(self._path)
        self._total = len(self._data)

    # ------------------------------------------------------------------
    # Propriétés DataSource
    # ------------------------------------------------------------------

    @property
    def fs(self) -> float:
        return self._fs_value

    @property
    def n_channels(self) -> int:
        return self._data.shape[1]

    @property
    def is_running(self) -> bool:
        return self._is_running

    # ------------------------------------------------------------------
    # Cycle de vie
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Remet le pointeur au début et démarre le cadençage."""
        self._cursor = 0
        self._total_served = 0
        self._start_time = time.monotonic()
        self._is_running = True

    def stop(self) -> None:
        """Arrête le rejeu."""
        self._is_running = False

    # ------------------------------------------------------------------
    # Lecture
    # ------------------------------------------------------------------

    def read(self, n: int) -> npt.NDArray[np.float64]:
        """Renvoie exactement n échantillons depuis la position courante.

        Raises
        ------
        StopIteration
            Quand la fin du fichier est atteinte et que `loop` est False.
        """
        if not self._is_running:
            raise RuntimeError("CsvReplaySource non démarrée ; appelez start() d'abord.")

        output = np.empty((n, self.n_channels), dtype=np.float64)
        filled = 0

        while filled < n:
            available = self._total - self._cursor
            if available == 0:
                if not self._loop:
                    raise StopIteration("Fin du fichier CSV ; loop=False.")
                self._cursor = 0
                available = self._total

            take = min(available, n - filled)
            output[filled : filled + take] = self._data[self._cursor : self._cursor + take]
            self._cursor += take
            filled += take

        self._total_served += n
        target = self._start_time + self._total_served / (self._fs_value * self._replay_speed)
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        return output

    # ------------------------------------------------------------------
    # Utilitaires internes
    # ------------------------------------------------------------------

    @staticmethod
    def _load(path: Path) -> tuple[npt.NDArray[np.float64], float]:
        """Charge le CSV et renvoie (données_canaux, fs)."""
        df = pd.read_csv(path)

        channel_cols = [c for c in df.columns if c.startswith("ch") and c[2:].isdigit()]
        if not channel_cols:
            raise ValueError(f"Aucune colonne de canal trouvée dans {path}.")
        channel_cols = sorted(channel_cols, key=lambda c: int(c[2:]))

        data = df[channel_cols].to_numpy(dtype=np.float64)

        json_path = path.with_suffix(".json")
        if json_path.exists():
            with json_path.open(encoding="utf-8") as f:
                meta = json.load(f)
            fs = float(meta["fs"])
        elif "timestamp_s" in df.columns and len(df) > 1:
            diffs = np.diff(df["timestamp_s"].to_numpy())
            fs = float(1.0 / np.mean(diffs))
        else:
            raise ValueError(
                f"Impossible de déterminer fs depuis {path} : "
                "ni fichier JSON voisin ni colonne timestamp_s utilisable."
            )

        return data, fs
