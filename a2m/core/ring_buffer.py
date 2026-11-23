"""Buffer circulaire numpy préalloué pour l'affichage temps réel."""

import numpy as np
import numpy.typing as npt


class RingBuffer:
    """Buffer circulaire multi-voies sans réallocation.

    Conçu pour un usage single-thread (producteur et lecteur dans le même
    thread Qt principal). Pas de verrou interne.

    Les données les plus anciennes sont écrasées silencieusement quand le
    buffer est plein.
    """

    def __init__(self, capacity: int, n_channels: int) -> None:
        """
        Parameters
        ----------
        capacity:
            Nombre total d'échantillons stockés (toutes voies confondues).
        n_channels:
            Nombre de voies.
        """
        if capacity <= 0 or n_channels <= 0:
            raise ValueError("capacity et n_channels doivent être > 0.")
        self._buf = np.zeros((capacity, n_channels), dtype=np.float64)
        self._capacity = capacity
        self._n_channels = n_channels
        self._write_pos: int = 0
        self._n_samples: int = 0

    # ------------------------------------------------------------------
    # Propriétés
    # ------------------------------------------------------------------

    @property
    def capacity(self) -> int:
        """Capacité totale en échantillons."""
        return self._capacity

    @property
    def n_channels(self) -> int:
        """Nombre de voies."""
        return self._n_channels

    @property
    def n_samples(self) -> int:
        """Nombre d'échantillons valides actuellement dans le buffer (≤ capacity)."""
        return self._n_samples

    # ------------------------------------------------------------------
    # Écriture
    # ------------------------------------------------------------------

    def write(self, data: npt.NDArray[np.float64]) -> None:
        """Écrit un bloc de données dans le buffer.

        Si le bloc dépasse la capacité, seuls les derniers `capacity`
        échantillons sont conservés. Le wrap-around est géré par deux
        tranches numpy, sans boucle Python.

        Parameters
        ----------
        data:
            Tableau de forme (n, n_channels).
        """
        n = len(data)
        if n == 0:
            return

        # Si le bloc est plus grand que la capacité, on tronque par le début.
        if n >= self._capacity:
            data = data[-self._capacity :]
            n = self._capacity

        end = self._write_pos + n
        if end <= self._capacity:
            self._buf[self._write_pos : end] = data
        else:
            first = self._capacity - self._write_pos
            self._buf[self._write_pos :] = data[:first]
            self._buf[: n - first] = data[first:]

        self._write_pos = end % self._capacity
        self._n_samples = min(self._n_samples + n, self._capacity)

    # ------------------------------------------------------------------
    # Lecture
    # ------------------------------------------------------------------

    def snapshot(self) -> npt.NDArray[np.float64]:
        """Renvoie tous les échantillons en ordre chronologique.

        Returns
        -------
        ndarray de forme (capacity, n_channels).  Les positions encore
        non remplies (début de l'acquisition) contiennent des zéros.
        Le tableau retourné est une copie indépendante du buffer interne.
        """
        return np.roll(self._buf, -self._write_pos, axis=0).copy()
