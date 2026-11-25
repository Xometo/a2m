"""Interface abstraite pour toutes les sources de données EMG."""

from abc import ABC, abstractmethod

import numpy as np
import numpy.typing as npt


class DataSource(ABC):
    """Interface commune à toutes les sources de données EMG.

    Chaque implémentation doit cadencer `read()` pour refléter le débit
    réel (temps réel ou rejeu) afin que le thread d'acquisition ne tourne
    pas à vide.
    """

    @property
    @abstractmethod
    def fs(self) -> float:
        """Fréquence d'échantillonnage en Hz."""
        ...

    @property
    @abstractmethod
    def n_channels(self) -> int:
        """Nombre de voies."""
        ...

    @property
    @abstractmethod
    def is_running(self) -> bool:
        """Vrai si la source est active."""
        ...

    @property
    def lost_samples(self) -> int:
        """Échantillons perdus en transmission depuis `start()` (0 si sans objet).

        Une source matérielle remplace les trous par des valeurs de bouche-trou
        pour garder l'horloge (index d'échantillon) juste, et les compte ici.
        """
        return 0

    @abstractmethod
    def start(self) -> None:
        """Démarre l'acquisition."""
        ...

    @abstractmethod
    def stop(self) -> None:
        """Arrête l'acquisition."""
        ...

    @abstractmethod
    def read(self, n: int) -> npt.NDArray[np.float64]:
        """Renvoie le prochain bloc de n échantillons.

        Parameters
        ----------
        n:
            Nombre d'échantillons à renvoyer.

        Returns
        -------
        ndarray de forme (n, n_channels), dtype float64.

        Raises
        ------
        RuntimeError
            Si la source n'est pas démarrée.
        StopIteration
            Si la source est épuisée (sources à durée finie, sans boucle).
        """
        ...
