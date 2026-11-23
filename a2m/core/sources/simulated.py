"""Source simulée : bruit blanc, bouffées musculaires et parasite 50 Hz."""

import time

import numpy as np
import numpy.typing as npt

from a2m.core.sources.base import DataSource


class SimulatedSource(DataSource):
    """Génère un signal EMG synthétique sans matériel.

    Le signal est composé de :
    - bruit blanc gaussien (plancher de bruit)
    - bouffées musculaires aléatoires par voie (bruit amplifié + enveloppe)
    - parasite sinusoïdal à 50 Hz

    La méthode `read()` bloque jusqu'à ce que le bloc de n échantillons
    serait disponible en temps réel (cadençage par `time.sleep`).
    """

    # Durée du cycle de bursts pré-générés (s) ; le signal se répète après.
    _HORIZON_S: float = 60.0

    def __init__(
        self,
        fs: float = 1000.0,
        n_channels: int = 4,
        seed: int | None = 0,
        noise_std: float = 0.05,
        artifact_amp: float = 0.02,
    ) -> None:
        """
        Parameters
        ----------
        fs:
            Fréquence d'échantillonnage en Hz.
        n_channels:
            Nombre de voies.
        seed:
            Graine du générateur aléatoire (None = non reproductible).
        noise_std:
            Écart-type du bruit blanc de base (unités arbitraires).
        artifact_amp:
            Amplitude du parasite 50 Hz.
        """
        self._fs = fs
        self._n_channels = n_channels
        self._seed = seed
        self._noise_std = noise_std
        self._artifact_amp = artifact_amp

        self._is_running: bool = False
        self._samples_generated: int = 0
        self._start_time: float = 0.0
        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._bursts: list[tuple[int, int, int, float]] = []
        self._n_horizon: int = 0

    # ------------------------------------------------------------------
    # Propriétés DataSource
    # ------------------------------------------------------------------

    @property
    def fs(self) -> float:
        return self._fs

    @property
    def n_channels(self) -> int:
        return self._n_channels

    @property
    def is_running(self) -> bool:
        return self._is_running

    # ------------------------------------------------------------------
    # Cycle de vie
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Initialise le générateur et démarre le cadençage."""
        self._rng = np.random.default_rng(self._seed)
        self._n_horizon = int(self._fs * self._HORIZON_S)
        self._bursts = self._generate_bursts()
        self._samples_generated = 0
        self._start_time = time.monotonic()
        self._is_running = True

    def stop(self) -> None:
        """Arrête la source."""
        self._is_running = False

    # ------------------------------------------------------------------
    # Lecture
    # ------------------------------------------------------------------

    def read(self, n: int) -> npt.NDArray[np.float64]:
        """Renvoie n échantillons simulés en respectant le temps réel."""
        if not self._is_running:
            raise RuntimeError("SimulatedSource non démarrée ; appelez start() d'abord.")

        data = self._generate_signal(n)

        self._samples_generated += n
        target = self._start_time + self._samples_generated / self._fs
        delay = target - time.monotonic()
        if delay > 0:
            time.sleep(delay)

        return data

    # ------------------------------------------------------------------
    # Génération interne
    # ------------------------------------------------------------------

    def _generate_bursts(self) -> list[tuple[int, int, int, float]]:
        """Pré-calcule les bouffées musculaires pour un cycle de _HORIZON_S.

        Chaque bouffée est (voie, début, fin, amplitude).
        """
        bursts: list[tuple[int, int, int, float]] = []
        for ch in range(self._n_channels):
            t = 0
            while t < self._n_horizon:
                gap = int(self._rng.uniform(0.5, 3.0) * self._fs)
                t += gap
                if t >= self._n_horizon:
                    break
                duration = int(self._rng.uniform(0.1, 0.5) * self._fs)
                amp = float(self._rng.uniform(5.0, 15.0)) * self._noise_std
                end = min(t + duration, self._n_horizon)
                bursts.append((ch, t, end, amp))
                t += duration
        return bursts

    def _generate_signal(self, n: int) -> npt.NDArray[np.float64]:
        """Génère n échantillons à partir de l'index courant."""
        sample_idx = np.arange(self._samples_generated, self._samples_generated + n)

        # Bruit blanc de base
        signal = self._rng.standard_normal((n, self._n_channels)) * self._noise_std

        # Parasite 50 Hz (identique sur toutes les voies)
        t = sample_idx / self._fs
        artifact = (self._artifact_amp * np.sin(2.0 * np.pi * 50.0 * t)).reshape(-1, 1)
        signal += artifact

        # Bouffées musculaires (modulées dans le cycle horizon)
        horizon_idx = sample_idx % self._n_horizon
        for ch, s, e, amp in self._bursts:
            mask = (horizon_idx >= s) & (horizon_idx < e)
            count = int(mask.sum())
            if count:
                signal[mask, ch] += self._rng.standard_normal(count) * amp

        return signal
