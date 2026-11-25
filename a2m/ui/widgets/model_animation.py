"""Animation du modèle linéaire, dessinée comme un réseau à une couche.

LDA et SVM linéaire calculent, pour chaque geste, une somme pondérée des
features standardisées ; le plus grand score l'emporte. C'est un réseau sans
couche cachée : une entrée par feature, une sortie par geste, un poids par
liaison. Deux temps, tous deux tirés de vraies valeurs :

1. Apprentissage (`show_weights`) : les poids de chaque modèle de la
   validation par session arrivent l'un après l'autre ; les liaisons passent
   en douceur d'un jeu de poids au suivant. Des impulsions parcourent les
   liaisons les plus fortes.
2. Démonstration (`set_data` + `play`) : de vraies fenêtres traversent le
   modèle final ; chaque sortie affiche sa part du score, la prédiction est
   signalée juste (vert) ou fausse (rouge).

Couleurs : bleu (accent) pour un poids positif, cuivre pour un négatif ;
épaisseur et opacité selon |poids| (ou |poids × feature| en démonstration).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from PyQt6.QtCore import QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from a2m.core.features import FEATURES
from a2m.core.ml import LinearModel
from a2m.ui.gestures import gesture_name
from a2m.ui.theme.palette import PALETTE, Palette

N_WINDOWS = 12  # fenêtres montrées par démonstration
FRAME_MS = 420  # durée d'une fenêtre
MORPH_MS = 450  # passage d'un jeu de poids au suivant
TICK_MS = 16  # ~60 images par seconde
TOP_PULSES = 16  # liaisons parcourues par une impulsion
PULSE_PERIOD_MS = 1100  # durée d'un trajet d'impulsion pendant l'apprentissage


def _bezier(a: QPointF, b: QPointF, t: float) -> QPointF:
    """Point d'une courbe en S horizontale de a vers b (mêmes points de contrôle que le dessin)."""
    dx = (b.x() - a.x()) * 0.5
    p1, p2 = QPointF(a.x() + dx, a.y()), QPointF(b.x() - dx, b.y())
    u = 1 - t
    x = u**3 * a.x() + 3 * u * u * t * p1.x() + 3 * u * t * t * p2.x() + t**3 * b.x()
    y = u**3 * a.y() + 3 * u * u * t * p1.y() + 3 * u * t * t * p2.y() + t**3 * b.y()
    return QPointF(x, y)


def _ease(t: float) -> float:
    """Accélération puis freinage (ease-in-out cubique)."""
    return 4 * t**3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


class ModelAnimation(QWidget):
    """Vue « réseau » d'un modèle linéaire, animée pendant et après l'entraînement."""

    def __init__(self, palette: Palette = PALETTE, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(720, 400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._palette = palette
        self._classes: list[str] = []
        self._features: list[str] = []
        self._shown = np.empty((0, 0))  # poids affichés (en cours de transition)
        self._from = np.empty((0, 0))
        self._to = np.empty((0, 0))
        self._morph = 1.0  # avancement de la transition (1 = terminée)
        self._folds_seen = 0
        self._model: LinearModel | None = None
        self._z = np.empty((0, 0))  # fenêtres standardisées
        self._truth: list[str] = []
        self._pred: list[str] = []
        self._frame = -1  # fenêtre montrée (-1 : aucune)
        self._t = 0.0  # avancement dans la fenêtre
        self._clock = 0.0  # temps des impulsions d'apprentissage (ms)
        self._timer = QTimer(self)
        self._timer.setInterval(TICK_MS)
        self._timer.timeout.connect(self._advance)

    # ------------------------------------------------------------------
    # État
    # ------------------------------------------------------------------

    @property
    def is_playing(self) -> bool:
        """Vrai pendant la démonstration sur de vraies fenêtres."""
        return 0 <= self._frame < len(self._truth)

    @property
    def is_animating(self) -> bool:
        """Vrai tant que quelque chose bouge (apprentissage ou démonstration)."""
        return self._timer.isActive()

    @property
    def n_windows(self) -> int:
        """Fenêtres prêtes pour la démonstration."""
        return len(self._truth)

    @property
    def folds_seen(self) -> int:
        """Jeux de poids reçus pendant l'apprentissage."""
        return self._folds_seen

    @property
    def correct(self) -> int:
        """Fenêtres de la démonstration correctement prédites."""
        return sum(t == p for t, p in zip(self._truth, self._pred, strict=True))

    # ------------------------------------------------------------------
    # Apprentissage
    # ------------------------------------------------------------------

    def start_learning(
        self, classes: list[str] | None = None, features: list[str] | None = None
    ) -> None:
        """Remet à zéro : réseau sans poids, impulsions en attente des premiers poids."""
        self._model = None
        self._truth, self._pred, self._frame = [], [], -1
        self._folds_seen = 0
        if classes is not None and features is not None:
            self._set_structure(classes, features)
            self._shown = np.zeros((len(classes), len(features)))
            self._from, self._to, self._morph = self._shown.copy(), self._shown.copy(), 1.0
        self._timer.start()
        self.update()

    def show_weights(self, coef: npt.ArrayLike, classes: list[str], features: list[str]) -> None:
        """Nouveau jeu de poids (un pli de la validation) : transition depuis l'affichage."""
        coef = np.asarray(coef, dtype=np.float64)
        if classes != self._classes or features != self._features or self._shown.size == 0:
            self._set_structure(classes, features)
            self._shown = np.zeros_like(coef)
        self._from, self._to, self._morph = self._shown.copy(), coef, 0.0
        self._folds_seen += 1
        self._timer.start()

    def _set_structure(self, classes: list[str], features: list[str]) -> None:
        self._classes, self._features = list(classes), list(features)

    # ------------------------------------------------------------------
    # Démonstration
    # ------------------------------------------------------------------

    def set_data(
        self, model: LinearModel, X: npt.ArrayLike, y: npt.ArrayLike, seed: int = 0
    ) -> None:
        """Modèle final et fenêtres réelles (gestes alternés) pour la démonstration."""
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
        coef = np.asarray(model.coef, dtype=np.float64)
        if list(model.classes) != self._classes or self._shown.shape != coef.shape:
            self._set_structure(list(model.classes), list(model.feature_names))
            self._shown = np.zeros_like(coef)
        self._from, self._to, self._morph = self._shown.copy(), coef, 0.0
        self._z = (X[order] - np.asarray(model.mean)) / np.asarray(model.scale)
        self._truth = y[order].tolist()
        self._pred = model.predict(X[order]).tolist() if order else []
        self._frame = -1
        self.update()

    def play(self) -> None:
        """Lance (ou relance) la démonstration depuis la première fenêtre."""
        if not self._truth:
            return
        self._frame, self._t = 0, 0.0
        self._timer.start()

    def stop(self) -> None:
        """Arrête toute animation ; les poids restent affichés."""
        self._timer.stop()
        self._frame = -1
        if self._to.size:
            self._shown, self._morph = self._to.copy(), 1.0
        self.update()

    def clear(self) -> None:
        """Plus de modèle à montrer."""
        self.stop()
        self._model = None
        self._classes, self._features = [], []
        self._shown = self._from = self._to = np.empty((0, 0))
        self._truth, self._pred = [], []
        self.update()

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs du dessin."""
        self._palette = palette
        self.update()

    def _advance(self) -> None:
        self._clock += TICK_MS
        if self._morph < 1.0:
            self._morph = min(1.0, self._morph + TICK_MS / MORPH_MS)
            k = _ease(self._morph)
            self._shown = self._from + (self._to - self._from) * k
        if self.is_playing:
            self._t += TICK_MS / FRAME_MS
            if self._t >= 1.0:
                self._t = 0.0
                self._frame += 1
                if self._frame >= len(self._truth):
                    self._frame = -1
                    self._timer.stop()
        self.update()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        """Pas d'animation hors de l'écran."""
        super().hideEvent(event)
        self._timer.stop()

    # ------------------------------------------------------------------
    # Dessin
    # ------------------------------------------------------------------

    def _geometry(self) -> tuple[list[QPointF], list[QPointF], float, float]:
        w, h = float(self.width()), float(self.height())
        n_in, n_out = len(self._features), len(self._classes)
        per = len(FEATURES)
        n_ch = max(1, n_in // per)
        top, bottom = 44.0, h - 52.0
        gap = 14.0
        step = (bottom - top - gap * (n_ch - 1)) / max(1, n_in - 1)
        x_in, x_out = w * 0.20, w * 0.66
        inputs = [QPointF(x_in, top + i * step + (i // per) * gap) for i in range(n_in)]
        out_step = (bottom - top) / max(1, n_out)
        outputs = [QPointF(x_out, top + out_step * (k + 0.5)) for k in range(n_out)]
        return inputs, outputs, step, out_step

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        pal = self._palette
        p.fillRect(self.rect(), QColor(pal.surface))
        if not self._classes or self._shown.size == 0:
            p.setPen(QColor(pal.text_faint))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Préparation des données…")
            return

        inputs, outputs, step, out_step = self._geometry()
        playing = self.is_playing
        z = self._z[self._frame] if playing else None
        weights = self._shown
        contrib = weights * z if z is not None else weights
        scale = float(np.max(np.abs(contrib))) or 1.0
        positive, negative = QColor(pal.accent), QColor(pal.highlight)

        base = QFont(self.font())
        small = QFont(base)
        small.setPointSizeF(max(7.5, base.pointSizeF() - 1.0))
        faint = QColor(pal.text_faint)

        # En-têtes de colonnes
        p.setFont(small)
        p.setPen(faint)
        p.drawText(
            QRectF(0, 8, inputs[0].x() + 12, 20),
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
            f"{len(self._features)} features",
        )
        p.drawText(
            QRectF(outputs[0].x() - 12, 8, 200, 20),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "gestes · score",
        )

        # Liaisons : courbes en S, des plus faibles aux plus fortes (les fortes dessus)
        order = np.argsort(np.abs(contrib), axis=None)
        for idx in order:
            k, j = divmod(int(idx), contrib.shape[1])
            strength = abs(float(contrib[k, j])) / scale
            if strength < 0.02:
                continue
            color = QColor(positive if weights[k, j] >= 0 else negative)
            color.setAlphaF(0.05 + 0.75 * strength**1.2)
            pen = QPen(color, 0.5 + 3.0 * strength)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            a, b = inputs[j], outputs[k]
            dx = (b.x() - a.x()) * 0.5
            path = QPainterPath(a)
            path.cubicTo(QPointF(a.x() + dx, a.y()), QPointF(b.x() - dx, b.y()), b)
            p.drawPath(path)

        # Impulsions le long des liaisons les plus fortes
        top_edges = order[::-1][:TOP_PULSES]
        p.setPen(Qt.PenStyle.NoPen)
        for rank, idx in enumerate(top_edges):
            k, j = divmod(int(idx), contrib.shape[1])
            if playing:
                t = min(1.0, self._t / 0.6)  # les impulsions arrivent aux 3/5 de la fenêtre
                if t >= 1.0:
                    continue
                t = _ease(t)
            else:
                if not self.is_animating:
                    break
                phase = (self._clock / PULSE_PERIOD_MS + rank / TOP_PULSES) % 1.0
                t = phase
            dot = _bezier(inputs[j], outputs[k], t)
            color = QColor(positive if weights[k, j] >= 0 else negative)
            halo = QColor(color)
            halo.setAlphaF(0.18)
            p.setBrush(halo)
            p.drawEllipse(dot, 6.5, 6.5)
            p.setBrush(color)
            p.drawEllipse(dot, 2.8, 2.8)

        # Entrées, groupées par voie
        r_in = max(4.0, min(7.5, step * 0.36))
        per = len(FEATURES)
        for j, inp in enumerate(inputs):
            ch = j // per
            ch_color = QColor(pal.channel_color(ch))
            fill = QColor(ch_color)
            activity = min(1.0, abs(float(z[j])) / 2.5) if z is not None else 0.0
            fill.setAlphaF(0.12 + 0.88 * activity)
            p.setPen(QPen(ch_color, 1.4))
            p.setBrush(fill)
            p.drawEllipse(inp, r_in, r_in)
            p.setFont(small)
            p.setPen(QColor(pal.text_muted))
            feat = self._features[j].split("_")[-1].upper()
            p.drawText(
                QRectF(inp.x() - r_in - 52, inp.y() - 9, 44, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                feat,
            )
            if j % per == 0:  # nom de la voie, centré sur son groupe
                group_mid = (inp.y() + inputs[min(j + per - 1, len(inputs) - 1)].y()) / 2
                p.setFont(base)
                p.setPen(QColor(pal.text))
                p.drawText(
                    QRectF(0, group_mid - 10, inp.x() - r_in - 62, 20),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"voie {ch + 1}",
                )

        # Sorties : nœud, nom, barre de score
        if z is not None and self._model is not None:
            scores = contrib.sum(axis=1) + np.asarray(self._model.intercept)
            share = np.exp(scores - scores.max())
            share /= share.sum()
            winner = int(np.argmax(scores))
            reveal = self._t > 0.6
        else:
            share = np.zeros(len(outputs))
            winner, reveal = -1, False
        bar_w = max(60.0, self.width() - outputs[0].x() - 190)
        for k, out in enumerate(outputs):
            label = self._classes[k]
            color = QColor(pal.gesture_color(label, self._classes))
            fill = QColor(color)
            fill.setAlphaF(0.3 + 0.7 * float(share[k]) if reveal else 0.3)
            ring = QPen(color, 1.6)
            if reveal and k == winner:
                good = self._truth[self._frame] == label
                ring = QPen(QColor(pal.success if good else pal.danger), 3.2)
            p.setPen(ring)
            p.setBrush(fill)
            p.drawEllipse(out, 11, 11)
            bold = QFont(base)
            bold.setBold(reveal and k == winner)
            p.setFont(bold)
            p.setPen(QColor(pal.text))
            p.drawText(
                QRectF(out.x() + 22, out.y() - 20, 160, 20),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom,
                gesture_name(label),
            )
            track = QRectF(out.x() + 22, out.y() + 4, bar_w, 5)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(pal.control))
            p.drawRoundedRect(track, 2.5, 2.5)
            if reveal:
                p.setBrush(QColor(pal.highlight))
                filled = QRectF(track.x(), track.y(), track.width() * float(share[k]), 5)
                p.drawRoundedRect(filled, 2.5, 2.5)

        # Légende
        p.setFont(base)
        p.setPen(QColor(pal.text_muted))
        if playing:
            truth, pred = self._truth[self._frame], self._pred[self._frame]
            index = f"{self._frame + 1}/{len(self._truth)}"
            text = f"Fenêtre {index} · geste réel : {gesture_name(truth)}"
            if reveal:
                verdict = "juste" if truth == pred else "erreur"
                text += f" → prédit : {gesture_name(pred)} ({verdict})"
        elif self._model is not None and self._truth:
            text = (
                f"{self.correct}/{len(self._truth)} fenêtres justes · bleu : poids positif, "
                "cuivre : poids négatif"
            )
        elif self._folds_seen:
            text = f"Poids du modèle de validation n° {self._folds_seen}"
        else:
            text = "Apprentissage en cours…"
        p.drawText(
            QRectF(0, self.height() - 34, self.width(), 24), Qt.AlignmentFlag.AlignCenter, text
        )
