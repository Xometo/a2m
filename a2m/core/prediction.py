"""Prédiction en direct : chaîne de l'entraînement appliquée en flux, lissée par vote (sans Qt).

    blocs bruts → StreamingFilter → FeatureExtractor → LinearModel → vote majoritaire

Filtre, fenêtrage et seuil ZC sont reconstruits à partir des paramètres
**enregistrés dans le modèle**, pas de la configuration courante : un modèle
garde le comportement qu'il avait à l'entraînement même si les réglages
changent ensuite. Les mêmes classes que l'entraînement (`StreamingFilter`,
`FeatureExtractor`) garantissent des features identiques.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
import numpy.typing as npt

from a2m.core.config import Config
from a2m.core.dsp import StreamingFilter
from a2m.core.features import FeatureExtractor
from a2m.core.ml import LinearModel


class MajorityVote:
    """Vote majoritaire sur les `size` dernières prédictions brutes.

    En cas d'égalité, le geste retenu précédemment est conservé s'il fait
    partie des ex aequo (pas de clignotement) ; sinon le plus récent des
    ex aequo l'emporte.
    """

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError(f"Taille du vote ({size}) ≥ 1 attendue.")
        self.size = size
        self._recent: deque[str] = deque(maxlen=size)
        self._current: str | None = None

    def reset(self) -> None:
        """Oublie les prédictions passées."""
        self._recent.clear()
        self._current = None

    @property
    def current(self) -> str | None:
        """Geste retenu (None avant la première prédiction)."""
        return self._current

    def push(self, label: str) -> tuple[str, float]:
        """Ajoute une prédiction brute ; renvoie (geste retenu, part des votes qu'il obtient)."""
        self._recent.append(label)
        counts = Counter(self._recent)
        best = max(counts.values())
        tied = {lab for lab, n in counts.items() if n == best}
        if self._current not in tied:
            self._current = next(lab for lab in reversed(self._recent) if lab in tied)
        return self._current, counts[self._current] / len(self._recent)

    def shares(self, classes: Sequence[str]) -> list[float]:
        """Part des votes de chaque classe dans la fenêtre de vote."""
        if not self._recent:
            return [0.0] * len(classes)
        counts = Counter(self._recent)
        return [counts[c] / len(self._recent) for c in classes]


@dataclass(frozen=True)
class Prediction:
    """Une décision, prise à la fin d'une fenêtre."""

    end_index: int  # dernier échantillon de la fenêtre, depuis le démarrage
    raw: str  # sortie du classifieur pour cette fenêtre
    smoothed: str  # geste retenu après vote
    confidence: float  # part des votes du geste retenu (0 à 1)


def incompatibility(model: LinearModel, fs: float, n_channels: int) -> str | None:
    """Raison pour laquelle le modèle ne peut pas lire cette source, ou None."""
    if n_channels != len(model.channel_names):
        return (
            f"La source a {n_channels} voies, le modèle en attend "
            f"{len(model.channel_names)} ({', '.join(model.channel_names)})."
        )
    if abs(fs - model.fs) > 1e-6:
        return f"La source est à {fs:g} Hz, le modèle a été entraîné à {model.fs:g} Hz."
    return None


def model_filter_config(model: LinearModel) -> Config:
    """Configuration du filtre telle qu'à l'entraînement du modèle."""
    f = model.filter
    return replace(
        Config(),
        fs=model.fs,
        n_channels=len(model.channel_names),
        bandpass_low=float(f["bandpass_low"]),
        bandpass_high=float(f["bandpass_high"]),
        bandpass_order=int(f["bandpass_order"]),
        notch_freq=float(f["notch_freq"]),
        notch_q=float(f["notch_q"]),
    )


class LivePredictor:
    """Applique un modèle enregistré à un flux de blocs bruts (n, n_voies)."""

    def __init__(self, model: LinearModel, vote_size: int) -> None:
        self.model = model
        self._filter = StreamingFilter(model_filter_config(model))
        self._extractor = FeatureExtractor(
            model.window_samples,
            model.step_samples,
            len(model.channel_names),
            model.zc_threshold,
        )
        self.vote = MajorityVote(vote_size)

    @property
    def classes(self) -> list[str]:
        """Gestes que le modèle sait reconnaître."""
        return list(self.model.classes)

    def latency_ms(self) -> float:
        """Retard typique entre un changement de geste et la décision lissée.

        Une demi-fenêtre pour que le nouveau geste domine les features, puis
        une majorité de votes à un pas d'intervalle.
        """
        return self.model.window_ms / 2 + (self.vote.size // 2 + 1) * self.model.step_ms

    def reset(self) -> None:
        """Nouvelle acquisition : filtre, fenêtres et vote repartent de zéro."""
        self._filter.reset()
        self._extractor.reset()
        self.vote.reset()

    def push(self, block: npt.ArrayLike) -> list[Prediction]:
        """Traite un bloc brut ; renvoie les décisions des fenêtres terminées dans ce bloc."""
        x = np.asarray(block, dtype=np.float64)
        features, ends = self._extractor.push(self._filter.process(x))
        if len(ends) == 0:
            return []
        out = []
        for end, raw in zip(ends, self.model.predict(features), strict=True):
            smoothed, confidence = self.vote.push(str(raw))
            out.append(Prediction(int(end), str(raw), smoothed, confidence))
        return out
