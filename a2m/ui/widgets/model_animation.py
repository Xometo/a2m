"""Animation du modèle linéaire : de vraies fenêtres traversent le vrai modèle.

LDA et SVM linéaire calculent, pour chaque geste, une somme pondérée des
features standardisées ; le plus grand score l'emporte. C'est un réseau à
une seule couche (sans couche cachée) : 16 entrées, une sortie par geste,
un poids par liaison. L'animation montre ce calcul pour quelques fenêtres :

- liaisons : bleu (accent) pour un poids positif, cuivre pour un négatif,
  épaisseur et opacité selon la contribution poids × feature ;
- entrées : intensité selon la valeur standardisée de la feature ;
- sorties : taille selon la part du score, anneau vert si la prédiction est
  juste, rouge sinon.

Rien n'est décoratif : chaque élément affiché est une valeur du modèle.
"""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from a2m.core.features import FEATURES
from a2m.core.ml import LinearModel
from a2m.ui.gestures import gesture_name
from a2m.ui.theme.palette import PALETTE, Palette

N_WINDOWS = 12  # fenêtres montrées par lecture
FRAME_MS = 320  # durée d'une fenêtre
TICK_MS = 33  # ~30 images par seconde
TOP_PULSES = 14  # liaisons parcourues par une impulsion (plus fortes contributions)


class ModelAnimation(QWidget):
    """Vue « réseau » d'un `LinearModel`, avec lecture animée de fenêtres réelles."""

    def __init__(self, palette: Palette = PALETTE, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(330)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._palette = palette
        self._model: LinearModel | None = None
        self._z: npt.NDArray[np.float64] = np.empty((0, 0))  # fenêtres standardisées
        self._truth: list[str] = []
        self._pred: list[str] = []
        self._coef: npt.NDArray[np.float64] = np.empty((0, 0))
        self._frame = -1  # fenêtre affichée (-1 : poids seuls)
        self._t = 0.0  # avancement dans la fenêtre (0 → 1)
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._advance)

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    @property
    def is_playing(self) -> bool:
        """Vrai pendant la lecture."""
        return self._timer.isActive()

    @property
    def n_windows(self) -> int:
        """Fenêtres prêtes à être montrées."""
        return len(self._truth)

    @property
    def correct(self) -> int:
        """Fenêtres montrées correctement prédites."""
        return sum(t == p for t, p in zip(self._truth, self._pred, strict=True))

    def clear(self) -> None:
        """Aucun modèle : message d'attente."""
        self._timer.stop()
        self._model = None
        self._truth, self._pred = [], []
        self._frame = -1
        self.update()

    def set_data(
        self, model: LinearModel, X: npt.ArrayLike, y: npt.ArrayLike, seed: int = 0
    ) -> None:
        """Choisit des fenêtres réelles (gestes alternés) et prépare la lecture."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y).astype(str)
        rng = np.random.default_rng(seed)
        by_class = {c: rng.permutation(np.flatnonzero(y == c)).tolist() for c in model.classes}
        order: list[int] = []
        while len(order) < N_WINDOWS and any(by_class.values()):
            for c in model.classes:
                if by_class[c] and len(order) < N_WINDOWS:
                    order.append(by_class[c].pop())
        self._model = model
        self._coef = np.asarray(model.coef, dtype=np.float64)
        self._z = (X[order] - np.asarray(model.mean)) / np.asarray(model.scale)
        self._truth = y[order].tolist()
        self._pred = model.predict(X[order]).tolist() if order else []
        self._frame = -1
        self.update()

    def play(self) -> None:
        """Lance (ou relance) la lecture depuis la première fenêtre."""
        if not self._truth:
            return
        self._frame, self._t = 0, 0.0
        self._timer.start()
        self.update()

    def stop(self) -> None:
        """Arrête la lecture et revient à la vue des poids."""
        self._timer.stop()
        self._frame = -1
        self.update()

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs du dessin."""
        self._palette = palette
        self.update()

    def _advance(self) -> None:
        self._t += TICK_MS / FRAME_MS
        if self._t >= 1.0:
            self._t = 0.0
            self._frame += 1
            if self._frame >= len(self._truth):
                self._timer.stop()
                self._frame = -1
        self.update()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        """Pas d'animation hors de l'écran."""
        super().hideEvent(event)
        if self.is_playing:
            self.stop()

    # ------------------------------------------------------------------
    # Dessin
    # ------------------------------------------------------------------

    def _layout(self) -> tuple[list[QPointF], list[QPointF], float]:
        w, h = self.width(), self.height()
        n_in = self._coef.shape[1]
        n_out = self._coef.shape[0]
        n_ch = max(1, n_in // len(FEATURES))
        top, bottom = 18.0, h - 44.0
        gap = 10.0  # espace entre deux voies
        step = (bottom - top - gap * (n_ch - 1)) / max(1, n_in - 1)
        x_in, x_out = w * 0.26, w * 0.70
        inputs = [QPointF(x_in, top + i * step + (i // len(FEATURES)) * gap) for i in range(n_in)]
        out_step = (bottom - top) / max(1, n_out)
        outputs = [QPointF(x_out, top + out_step * (k + 0.5)) for k in range(n_out)]
        return inputs, outputs, step

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self._palette
        p.fillRect(self.rect(), QColor(pal.surface))
        if self._model is None or self._coef.size == 0:
            p.setPen(QColor(pal.text_faint))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Entraînez un modèle pour voir de vraies fenêtres le traverser.",
            )
            return
        model = self._model
        inputs, outputs, step = self._layout()
        active = 0 <= self._frame < len(self._truth)
        z = self._z[self._frame] if active else None
        contrib = self._coef * z if z is not None else self._coef
        scale = float(np.max(np.abs(contrib))) or 1.0

        # Liaisons
        positive, negative = QColor(pal.accent), QColor(pal.highlight)
        for k, out in enumerate(outputs):
            for j, inp in enumerate(inputs):
                strength = abs(contrib[k, j]) / scale
                color = QColor(positive if self._coef[k, j] >= 0 else negative)
                color.setAlphaF(0.06 + 0.6 * strength ** (0.7 if active else 1.0))
                p.setPen(QPen(color, 0.6 + 2.6 * strength))
                p.drawLine(inp, out)

        # Impulsions : les plus fortes contributions, de l'entrée vers la sortie
        if active:
            flat = np.argsort(np.abs(contrib), axis=None)[::-1][:TOP_PULSES]
            ease = 1 - (1 - self._t) ** 2
            for idx in flat:
                k, j = divmod(int(idx), contrib.shape[1])
                a, b = inputs[j], outputs[k]
                dot = QPointF(a.x() + (b.x() - a.x()) * ease, a.y() + (b.y() - a.y()) * ease)
                color = QColor(positive if self._coef[k, j] >= 0 else negative)
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(color)
                p.drawEllipse(dot, 3.2, 3.2)

        # Entrées
        small = QFont(self.font())
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1.5))
        p.setFont(small)
        r_in = max(3.5, min(7.0, step * 0.38))
        for j, inp in enumerate(inputs):
            ch = j // len(FEATURES)
            fill = QColor(pal.channel_color(ch))
            fill.setAlphaF(min(1.0, 0.15 + abs(float(z[j])) / 2.5) if z is not None else 0.25)
            p.setPen(QPen(QColor(pal.channel_color(ch)), 1.2))
            p.setBrush(fill)
            p.drawEllipse(inp, r_in, r_in)
            p.setPen(QColor(pal.text_muted))
            name = model.feature_names[j].replace("_", " · ").upper()
            p.drawText(
                QRectF(0, inp.y() - 9, inp.x() - r_in - 8, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                name,
            )

        # Sorties
        if z is not None:
            scores = contrib.sum(axis=1) + np.asarray(model.intercept)
            share = np.exp(scores - scores.max())
            share /= share.sum()
            winner = int(np.argmax(scores))
        else:
            share = np.full(len(outputs), 1 / len(outputs))
            winner = -1
        normal = QFont(self.font())
        for k, out in enumerate(outputs):
            label = model.classes[k]
            color = QColor(pal.gesture_color(label, model.classes))
            radius = 9 + 13 * math.sqrt(float(share[k])) if z is not None else 11
            fill = QColor(color)
            fill.setAlphaF(0.35 + 0.65 * float(share[k]) if z is not None else 0.35)
            p.setBrush(fill)
            if k == winner and self._t > 0.55:  # résultat après l'arrivée des impulsions
                good = self._truth[self._frame] == label
                p.setPen(QPen(QColor(pal.success if good else pal.danger), 3))
            else:
                p.setPen(QPen(color, 1.2))
            p.drawEllipse(out, radius, radius)
            normal.setBold(k == winner)
            p.setFont(normal)
            p.setPen(QColor(pal.text))
            p.drawText(
                QRectF(out.x() + 30, out.y() - 11, self.width() - out.x() - 30, 22),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                gesture_name(label),
            )

        # Légende du bas
        normal.setBold(False)
        p.setFont(normal)
        p.setPen(QColor(pal.text_muted))
        if active:
            truth, pred = self._truth[self._frame], self._pred[self._frame]
            verdict = "juste" if truth == pred else "erreur"
            text = (
                f"Fenêtre {self._frame + 1}/{len(self._truth)} · geste réel : "
                f"{gesture_name(truth)} → prédit : {gesture_name(pred)} ({verdict})"
            )
        else:
            text = (
                f"{self.correct}/{len(self._truth)} fenêtres justes sur cet échantillon · "
                "liaisons : bleu = poids positif, cuivre = poids négatif"
            )
        p.drawText(
            QRectF(0, self.height() - 30, self.width(), 24), Qt.AlignmentFlag.AlignCenter, text
        )
