"""Page « Prédiction live » : geste reconnu en direct, main virtuelle et chronologie."""

import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.mapping import GestureMapping, HandPose, load_mapping, step_pose
from a2m.core.ml import CLASSIFIERS, LinearModel, active_model_path
from a2m.core.prediction import LivePredictor, Prediction, incompatibility
from a2m.ui.acquisition_controller import AcquisitionController, SourceInfo
from a2m.ui.formatting import fmt_date
from a2m.ui.gestures import gesture_name
from a2m.ui.hand_asset import LoadedHand
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.hand_view import HandLoader, HandView
from a2m.ui.widgets.source_picker import SourcePicker
from a2m.ui.widgets.spinner import LoadingState
from a2m.ui.widgets.status_pill import StatusPill

TIMELINE_EVERY = 3  # la chronologie est redessinée une image sur trois (~10 Hz)


@dataclass(frozen=True)
class TimelinePoint:
    """Décision gardée pour la chronologie."""

    time_s: float  # fin de la fenêtre, depuis le démarrage
    raw: str
    smoothed: str


class PredictionPage(Page):
    """Applique le modèle actif à l'acquisition en cours.

    La prédiction suit toute acquisition du contrôleur, qu'elle ait été lancée
    ici ou depuis une autre page. Le modèle est relu à chaque affichage de la
    page (hors acquisition) ; le mapping des doigts aussi.
    """

    navigate_requested = pyqtSignal(str)  # clé de page

    def __init__(
        self,
        config: Config,
        controller: AcquisitionController,
        palette: Palette,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Prédiction live", "Geste reconnu en direct et main virtuelle", parent)
        self._cfg = config
        self._ctrl = controller
        self._palette = palette
        self._model: LinearModel | None = None
        self._model_error = ""
        self._mapping = GestureMapping()
        self._predictor: LivePredictor | None = None
        # Suivi par les signaux started/stopped : `started` part avant le lancement du
        # thread, quand `controller.is_running` vaut encore False.
        self._running = False
        self._fs = config.fs
        self._history: deque[TimelinePoint] = deque()
        self._last: Prediction | None = None
        self._pred_times: deque[float] = deque()
        self._target = HandPose.uniform(0.0)
        self._pose = HandPose.uniform(0.0)
        self._last_tick = time.monotonic()
        self._tick = 0
        self._loader: HandLoader | None = None
        self._vote_rows: dict[str, tuple[QLabel, QProgressBar]] = {}

        # Vue 3D créée vide avant l'affichage de la fenêtre (voir HandView).
        self._hand = HandView(palette, deferred=True)

        self._build_actions()
        self._build_body()

        self._timer = QTimer(self)
        self._timer.setInterval(config.ui_refresh_ms)
        self._timer.timeout.connect(self._on_tick)

        controller.started.connect(self._on_started)
        controller.stopped.connect(self._on_stopped)
        controller.block_ready.connect(self._on_block)

        self.reload_model()
        self._show_idle()
        self.apply_palette(palette)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_actions(self) -> None:
        self._picker = SourcePicker(self._cfg)
        self.actions.addWidget(self._picker)
        self._start_btn = QPushButton("Démarrer")
        self._start_btn.setObjectName("Primary")
        self._start_btn.clicked.connect(self.start_acquisition)
        self.actions.addWidget(self._start_btn)
        self._stop_btn = QPushButton("Arrêter")
        self._stop_btn.setObjectName("Danger")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._ctrl.stop)
        self.actions.addWidget(self._stop_btn)

    def _build_body(self) -> None:
        self.content.addWidget(self._build_model_card())
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addWidget(self._build_gesture_card(), stretch=2)
        row.addWidget(self._build_hand_card(), stretch=3)
        self.content.addLayout(row, stretch=1)
        self.content.addWidget(self._build_timeline_card())

    def _build_model_card(self) -> Card:
        card = Card()
        row = QHBoxLayout()
        row.setSpacing(12)
        self._model_pill = StatusPill()
        row.addWidget(self._model_pill)
        self._model_text = QLabel()
        self._model_text.setObjectName("Muted")
        self._model_text.setWordWrap(True)
        row.addWidget(self._model_text, stretch=1)
        self._training_btn = QPushButton("Ouvrir l'entraînement")
        self._training_btn.clicked.connect(lambda: self.navigate_requested.emit("training"))
        row.addWidget(self._training_btn)
        card.body.addLayout(row)
        return card

    def _build_gesture_card(self) -> Card:
        card = Card("Geste reconnu")
        self._state_pill = StatusPill()
        card.header.addWidget(self._state_pill)
        self._gesture_label = QLabel("—")
        self._gesture_label.setObjectName("GestureHero")
        card.body.addWidget(self._gesture_label)
        self._gesture_sub = QLabel()
        self._gesture_sub.setObjectName("Muted")
        self._gesture_sub.setWordWrap(True)
        card.body.addWidget(self._gesture_sub)

        votes_title = QLabel("Votes")
        votes_title.setObjectName("StatLabel")
        card.body.addWidget(votes_title)
        self._votes_grid = QGridLayout()
        self._votes_grid.setHorizontalSpacing(12)
        self._votes_grid.setVerticalSpacing(8)
        card.body.addLayout(self._votes_grid)
        card.body.addStretch()

        metrics = QGridLayout()
        metrics.setHorizontalSpacing(16)
        self._metric_labels: dict[str, QLabel] = {}
        for col, (key, title) in enumerate(
            [("rate", "Décisions / s"), ("latency", "Retard estimé"), ("vote", "Lissage")]
        ):
            name = QLabel(title)
            name.setObjectName("StatLabel")
            value = QLabel("—")
            value.setObjectName("StatValueSmall")
            metrics.addWidget(name, 0, col)
            metrics.addWidget(value, 1, col)
            self._metric_labels[key] = value
        card.body.addLayout(metrics)
        return card

    def _build_hand_card(self) -> Card:
        card = Card("Main virtuelle", object_name="PlotCard")
        self._hand_stack = QStackedWidget()
        self._hand_stack.setObjectName("InCard")
        self._loading = LoadingState(
            self._palette,
            "Chargement de la main 3D…",
            "Préparation du modèle, quelques secondes au plus",
        )
        self._hand_stack.addWidget(self._loading)
        self._hand_stack.addWidget(self._hand)
        card.body.addWidget(self._hand_stack, stretch=1)
        self._pose_text = QLabel()
        self._pose_text.setObjectName("Muted")
        self._pose_text.setWordWrap(True)
        card.body.addWidget(self._pose_text)
        return card

    def _build_timeline_card(self) -> Card:
        card = Card("Chronologie")
        self._legend = QLabel()
        self._legend.setObjectName("Muted")
        self._legend.setTextFormat(Qt.TextFormat.RichText)
        card.header.addWidget(self._legend)
        plot = pg.PlotWidget()
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(x=False, y=False)
        plot.hideButtons()
        plot.setFixedHeight(110)
        item = plot.getPlotItem()
        item.setYRange(0, 2, padding=0)
        item.setXRange(-self._cfg.prediction_history_s, 0, padding=0)
        item.getAxis("left").setTicks([[(0.5, "lissé"), (1.5, "brut")]])
        item.getAxis("left").setWidth(44)
        item.setLabel("bottom", "s")
        self._timeline_image = pg.ImageItem(axisOrder="row-major")
        item.addItem(self._timeline_image)
        self._timeline_plot = plot
        card.body.addWidget(plot)
        return card

    # ------------------------------------------------------------------
    # Modèle et mapping
    # ------------------------------------------------------------------

    @property
    def model(self) -> LinearModel | None:
        """Modèle actif chargé (None s'il n'y en a pas ou s'il est illisible)."""
        return self._model

    def reload_model(self) -> None:
        """Relit le modèle actif et le mapping des doigts (sans effet pendant une acquisition)."""
        if self._predictor is not None:
            return
        self._model, self._model_error = None, ""
        path = active_model_path(self._cfg.models_dir)
        if path is not None:
            try:
                self._model = LinearModel.load(path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self._model_error = f"Modèle {path.name} illisible : {exc}"
        classes = self._model.classes if self._model else []
        try:
            self._mapping = load_mapping(self._cfg.mapping_path, classes)
        except (OSError, ValueError):
            self._mapping = GestureMapping().ensure(classes)
        self._update_model_card()
        self._build_vote_rows(classes)
        self._update_legend(classes)
        self._update_start_enabled()

    def _update_model_card(self) -> None:
        m = self._model
        self._training_btn.setVisible(m is None)
        if m is None:
            self._model_pill.set_state("Aucun modèle", "warn" if not self._model_error else "error")
            self._model_text.setText(
                self._model_error
                or "Entraînez puis enregistrez un modèle depuis la page Entraînement."
            )
            return
        self._model_pill.set_state("Modèle actif", "ok")
        loso = "—" if m.loso_accuracy is None else f"{100 * m.loso_accuracy:.0f} %"
        self._model_text.setText(
            f"{CLASSIFIERS.get(m.classifier, m.classifier)} du {fmt_date(_parse(m.trained_at))} · "
            f"{len(m.sessions)} sessions · LOSO {loso} · fenêtre {m.window_ms:g} ms, pas "
            f"{m.step_ms:g} ms · {', '.join(gesture_name(c) for c in m.classes)}"
        )

    def _build_vote_rows(self, classes: list[str]) -> None:
        if list(self._vote_rows) == classes:
            return  # mêmes gestes : on garde les lignes existantes
        while self._votes_grid.count():
            widget = self._votes_grid.takeAt(0).widget()
            if widget is not None:
                widget.hide()  # sinon visible, hors grille, jusqu'à sa destruction
                widget.deleteLater()
        self._vote_rows = {}
        for r, label in enumerate(classes):
            name = QLabel(gesture_name(label))
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            self._votes_grid.addWidget(name, r, 0)
            self._votes_grid.addWidget(bar, r, 1)
            self._vote_rows[label] = (name, bar)
        self._votes_grid.setColumnStretch(1, 1)

    def _update_legend(self, classes: list[str]) -> None:
        parts = [
            f'<span style="color:{self._palette.gesture_color(c, classes)}">■</span> '
            f"{gesture_name(c)}"
            for c in classes
        ]
        self._legend.setText("&nbsp;&nbsp;".join(parts))

    # ------------------------------------------------------------------
    # Acquisition
    # ------------------------------------------------------------------

    @property
    def predictor(self) -> LivePredictor | None:
        """Prédicteur actif pendant une acquisition compatible avec le modèle."""
        return self._predictor

    @property
    def current_gesture(self) -> str | None:
        """Geste retenu après vote (None avant la première décision)."""
        return self._last.smoothed if self._last else None

    @property
    def pose(self) -> HandPose:
        """Pose actuelle de la main virtuelle (en route vers la pose du geste)."""
        return self._pose

    @property
    def history(self) -> list[TimelinePoint]:
        """Décisions récentes (chronologie)."""
        return list(self._history)

    def start_acquisition(self) -> None:
        """Démarre la source choisie si elle convient au modèle actif."""
        if self._ctrl.is_running or self._model is None:
            return
        source = self._picker.create_source()
        if source is None:
            return
        reason = incompatibility(self._model, source.fs, source.n_channels)
        if reason is not None:
            self._state_pill.set_state("Source incompatible", "error")
            self._gesture_sub.setText(reason)
            return
        self._ctrl.start(source, self._picker.label())

    def _update_start_enabled(self) -> None:
        running = self._running
        self._start_btn.setEnabled(not running and self._model is not None)
        self._stop_btn.setEnabled(running)
        self._picker.setEnabled(not running)

    def _on_started(self, info: SourceInfo) -> None:
        self._running = True
        self.reload_model()
        self._history.clear()
        self._pred_times.clear()
        self._last = None
        self._fs = info.fs
        self._update_start_enabled()
        if self._model is None:
            self._state_pill.set_state("Pas de modèle", "warn")
            return
        reason = incompatibility(self._model, info.fs, info.n_channels)
        if reason is not None:
            self._state_pill.set_state("Source incompatible", "error")
            self._gesture_sub.setText(reason)
            return
        self._predictor = LivePredictor(self._model, self._cfg.vote_size)
        self._state_pill.set_state("En attente de données", "neutral")
        self._gesture_sub.setText(f"Première décision après {self._model.window_ms:g} ms.")
        self._metric_labels["latency"].setText(f"~{self._predictor.latency_ms():.0f} ms")
        self._metric_labels["vote"].setText(f"{self._cfg.vote_size} décisions")
        self._last_tick = time.monotonic()
        self._timer.start()

    def _on_stopped(self) -> None:
        self._running = False
        self._predictor = None
        self._timer.stop()
        self._update_start_enabled()
        self._show_idle()

    def _on_block(self, block: object) -> None:
        predictor = self._predictor
        if predictor is None:
            return
        try:
            predictions = predictor.push(np.asarray(block, dtype=np.float64))
        except ValueError as exc:  # forme inattendue : on arrête de prédire, sans planter
            self._predictor = None
            self._state_pill.set_state("Erreur", "error")
            self._gesture_sub.setText(str(exc))
            return
        if not predictions:
            return
        now = time.monotonic()
        horizon = self._cfg.prediction_history_s
        for p in predictions:
            self._history.append(TimelinePoint(p.end_index / self._fs, p.raw, p.smoothed))
            self._pred_times.append(now)
        last_time = self._history[-1].time_s
        while self._history and self._history[0].time_s < last_time - horizon:
            self._history.popleft()
        self._last = predictions[-1]
        self._target = self._mapping.pose_for(self._last.smoothed)

    # ------------------------------------------------------------------
    # Rafraîchissement (thread principal, ~30 Hz)
    # ------------------------------------------------------------------

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt, self._last_tick = now - self._last_tick, now
        self._advance_pose(dt)
        self._refresh_gesture(now)
        self._tick += 1
        if self._tick % TIMELINE_EVERY == 0:
            self._refresh_timeline()

    def _advance_pose(self, dt: float) -> None:
        travel = self._cfg.finger_travel_s
        max_delta = 1.0 if travel <= 0 else dt / travel
        pose = step_pose(self._pose, self._target, max_delta)
        if pose != self._pose:
            self._pose = pose
            self._hand.set_pose(pose)

    def _refresh_gesture(self, now: float) -> None:
        while self._pred_times and self._pred_times[0] < now - 1.0:
            self._pred_times.popleft()
        self._metric_labels["rate"].setText(str(len(self._pred_times)))
        last, predictor = self._last, self._predictor
        if last is None or predictor is None:
            return
        self._state_pill.set_state("En cours", "ok")
        self._gesture_label.setText(gesture_name(last.smoothed))
        detail = f"Confiance {100 * last.confidence:.0f} % (part des votes)"
        if last.raw != last.smoothed:
            detail += f" · dernière fenêtre : {gesture_name(last.raw)}"
        self._gesture_sub.setText(detail)
        for label, share in zip(predictor.classes, predictor.vote.shares(predictor.classes)):
            if label in self._vote_rows:
                self._vote_rows[label][1].setValue(round(100 * share))
        flex = ", ".join(f"{100 * v:.0f}" for v in self._target.flexion)
        self._pose_text.setText(f"Consigne des doigts (flexion %, pouce → auriculaire) : {flex}")

    def _refresh_timeline(self) -> None:
        points = list(self._history)
        if not points:
            self._timeline_image.clear()
            return
        classes = self._model.classes if self._model else []
        colors = {c: QColor(self._palette.gesture_color(c, classes)).getRgb() for c in classes}
        missing = QColor(self._palette.surface).getRgb()
        image = np.empty((2, len(points), 4), dtype=np.uint8)
        for i, p in enumerate(points):
            image[0, i] = colors.get(p.smoothed, missing)
            image[1, i] = colors.get(p.raw, missing)
        step_s = self._model.step_ms / 1000 if self._model else 0.05
        end = points[-1].time_s
        self._timeline_image.setImage(image, autoLevels=False)
        # Chaque décision couvre le pas qui la précède ; temps relatif à la dernière.
        x0 = points[0].time_s - step_s - end
        self._timeline_image.setRect(QRectF(x0, 0, len(points) * step_s, 2))

    def _show_idle(self) -> None:
        if self._model is None:
            self._state_pill.set_state("Pas de modèle", "warn")
        else:
            self._state_pill.set_state("Arrêtée", "neutral")
        if self._last is None:
            self._gesture_label.setText("—")
            self._gesture_sub.setText(
                "Démarrez une source : la prédiction suit aussi une acquisition lancée "
                "depuis une autre page."
            )
        for _name, bar in self._vote_rows.values():
            bar.setValue(0)
        self._metric_labels["rate"].setText("—")

    # ------------------------------------------------------------------
    # Main 3D et palette
    # ------------------------------------------------------------------

    @property
    def hand_view(self) -> HandView:
        """Vue 3D de la main."""
        return self._hand

    def _on_hand_loaded(self, model: LoadedHand) -> None:
        if self._hand.is_loaded:
            return
        self._hand.set_model(model)
        self._hand_stack.setCurrentWidget(self._hand)
        self._hand.set_pose(self._pose)

    def shutdown(self) -> None:
        """Attend la fin d'un chargement de la main en cours (avant fermeture)."""
        if self._loader is not None and self._loader.isRunning():
            self._loader.wait()

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs de la chronologie, de la légende et de la main."""
        self._palette = palette
        self._timeline_plot.setBackground(palette.plot_bg)
        item = self._timeline_plot.getPlotItem()
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen(pg.mkPen(palette.border_strong))
            axis.setTextPen(pg.mkPen(palette.text_faint))
        self._loading.apply_palette(palette)
        self._hand.apply_palette(palette)
        self._update_legend(self._model.classes if self._model else [])
        self._refresh_timeline()

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Relit le modèle actif ; à la première ouverture, charge la main 3D."""
        super().showEvent(event)
        if not self._ctrl.is_running:
            self.reload_model()
        if not self._hand.is_loaded and self._loader is None:
            self._loader = HandLoader(self._cfg.hand_model_path, self)
            self._loader.loaded.connect(self._on_hand_loaded)
            self._loader.start()


def _parse(value: str) -> datetime | None:
    """Date ISO 8601 du modèle, None si illisible."""
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None
