"""Features EMG (RMS, MAV, ZC, WL) et fenêtrage glissant en flux (sans Qt).

Les quatre features sont simples à recalculer en C sur l'ESP32 : sommes,
valeurs absolues, une racine carrée.

- RMS : racine de la moyenne des carrés.
- MAV : moyenne des valeurs absolues.
- ZC  : nombre de passages par zéro dont l'écart entre les deux échantillons
  dépasse un seuil (évite de compter le bruit autour de zéro).
- WL  : longueur de la courbe, somme des |x[i+1] − x[i]|.

Ordre des features (repris tel quel dans le modèle exporté) : voie par voie,
`ch1_rms, ch1_mav, ch1_zc, ch1_wl, ch2_rms, ...`.

`FeatureExtractor` reçoit le signal filtré par blocs de taille quelconque et
produit une fenêtre tous les `step` échantillons : la même classe sert à
l'entraînement (session entière en un bloc) et à la prédiction en direct
(blocs du thread d'acquisition), avec des features identiques.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from numpy.lib.stride_tricks import sliding_window_view

FEATURES: tuple[str, ...] = ("rms", "mav", "zc", "wl")


def feature_names(channel_names: Sequence[str]) -> list[str]:
    """Noms des features dans l'ordre du vecteur : voie par voie, puis RMS, MAV, ZC, WL."""
    return [f"{ch}_{feat}" for ch in channel_names for feat in FEATURES]


def window_samples(duration_ms: float, fs: float) -> int:
    """Durée en ms convertie en nombre d'échantillons (au moins 1)."""
    return max(1, int(round(duration_ms * fs / 1000.0)))


def compute_features(windows: npt.ArrayLike, zc_threshold: float) -> npt.NDArray[np.float64]:
    """Features de fenêtres déjà découpées.

    Parameters
    ----------
    windows:
        Tableau (k, n_channels, W) : k fenêtres de W échantillons, ou
        (W, n_channels) pour une seule fenêtre.
    zc_threshold:
        Écart minimal entre deux échantillons de signes opposés pour compter
        un passage par zéro (même unité que le signal).

    Returns
    -------
    Tableau (k, 4 × n_channels), ou (4 × n_channels,) pour une seule fenêtre.
    """
    w = np.asarray(windows, dtype=np.float64)
    single = w.ndim == 2
    if single:
        w = w.T[np.newaxis]  # (1, n_channels, W)
    if w.ndim != 3 or w.shape[2] < 2:
        raise ValueError(f"Fenêtres de forme {w.shape} ; attendu (k, n_channels, W ≥ 2).")
    rms = np.sqrt(np.mean(w * w, axis=2))
    mav = np.mean(np.abs(w), axis=2)
    a, b = w[:, :, :-1], w[:, :, 1:]
    diff = np.abs(b - a)
    zc = np.sum((a * b < 0) & (diff >= zc_threshold), axis=2).astype(np.float64)
    wl = np.sum(diff, axis=2)
    out = np.stack([rms, mav, zc, wl], axis=2).reshape(w.shape[0], -1)  # voie par voie
    return out[0] if single else out


class FeatureExtractor:
    """Fenêtrage glissant en flux : une fenêtre de `window` échantillons tous les `step`.

    La première fenêtre se termine à l'échantillon `window − 1`, les suivantes
    tous les `step` échantillons. Le découpage des blocs reçus n'a aucune
    influence sur les fenêtres produites.
    """

    def __init__(self, window: int, step: int, n_channels: int, zc_threshold: float) -> None:
        if window < 2 or step < 1:
            raise ValueError(f"Fenêtre ({window}) ≥ 2 et pas ({step}) ≥ 1 attendus.")
        self.window = window
        self.step = step
        self.n_channels = n_channels
        self.zc_threshold = zc_threshold
        self.reset()

    def reset(self) -> None:
        """Oublie les échantillons reçus (nouvelle acquisition)."""
        self._tail = np.empty((0, self.n_channels))
        self._n_seen = 0  # échantillons reçus depuis reset()
        self._next_end = self.window - 1  # index absolu de fin de la prochaine fenêtre

    @property
    def n_seen(self) -> int:
        """Échantillons reçus depuis le dernier `reset()`."""
        return self._n_seen

    def push(self, block: npt.ArrayLike) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
        """Ajoute un bloc (n, n_channels) de signal filtré.

        Returns
        -------
        (features, ends) : features (k, 4 × n_channels) des fenêtres terminées
        dans ce bloc, et index absolu (depuis `reset()`) du dernier échantillon
        de chacune.
        """
        x = np.asarray(block, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"Bloc de forme {x.shape} ; attendu (n, {self.n_channels}).")
        buf = np.concatenate([self._tail, x]) if len(self._tail) else x
        buf_start = self._n_seen - len(self._tail)  # index absolu de buf[0]
        self._n_seen += len(x)

        last = self._n_seen - 1
        if self._next_end > last:
            ends = np.empty(0, dtype=np.int64)
            features = np.empty((0, len(FEATURES) * self.n_channels))
        else:
            ends = np.arange(self._next_end, last + 1, self.step, dtype=np.int64)
            starts = ends - self.window + 1 - buf_start
            views = sliding_window_view(buf, self.window, axis=0)  # (len-W+1, C, W)
            features = compute_features(views[starts], self.zc_threshold)
            self._next_end = int(ends[-1]) + self.step

        keep_from = max(0, self._next_end - self.window + 1 - buf_start)
        self._tail = buf[keep_from:].copy()
        return features, ends
