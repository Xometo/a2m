"""Mesure du débit réel d'une source (échantillons par seconde)."""

from collections import deque


class RateMeter:
    """Estime la fréquence d'échantillonnage réelle sur une fenêtre glissante.

    Les instants sont fournis par l'appelant (horloge monotone), ce qui rend
    la classe déterministe et testable sans attendre.
    """

    def __init__(self, window_s: float = 2.0) -> None:
        """
        Parameters
        ----------
        window_s:
            Durée de la fenêtre glissante d'estimation, en secondes.
        """
        if window_s <= 0:
            raise ValueError("window_s doit être strictement positif")
        self._window_s = window_s
        self._events: deque[tuple[float, int]] = deque()
        self._total = 0

    @property
    def total_samples(self) -> int:
        """Nombre total d'échantillons reçus depuis la dernière remise à zéro."""
        return self._total

    def reset(self) -> None:
        """Oublie toutes les mesures."""
        self._events.clear()
        self._total = 0

    def add(self, n_samples: int, t: float) -> None:
        """Enregistre la réception de `n_samples` échantillons à l'instant `t` (s)."""
        self._events.append((t, n_samples))
        self._total += n_samples
        self._trim(t)

    def rate(self, t: float) -> float | None:
        """Renvoie le débit estimé (Hz) à l'instant `t`, ou None si insuffisant.

        Le premier bloc de la fenêtre sert de référence temporelle : seuls les
        échantillons reçus après lui sont comptés.
        """
        self._trim(t)
        if len(self._events) < 2:
            return None
        t0 = self._events[0][0]
        span = self._events[-1][0] - t0
        if span <= 0:
            return None
        n = sum(count for _, count in list(self._events)[1:])
        return n / span

    def _trim(self, t: float) -> None:
        while self._events and self._events[0][0] < t - self._window_s:
            self._events.popleft()
