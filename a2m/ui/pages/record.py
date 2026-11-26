"""Page « Enregistrement » : protocole guidé et sauvegarde de sessions étiquetées."""

import math
from datetime import datetime
from typing import Any

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.dataset import SessionWriter, new_session_id
from a2m.core.mapping import GestureMapping, gesture_list, load_mapping
from a2m.core.protocol import (
    Cue,
    Phase,
    ProtocolPlan,
    ProtocolRunner,
    ProtocolSettings,
    RunnerState,
)
from a2m.core.ring_buffer import RingBuffer
from a2m.ui.acquisition_controller import AcquisitionController
from a2m.ui.formatting import fmt_duration, fmt_float
from a2m.ui.gestures import gesture_hint, gesture_name
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.fields import setup_spin_box
from a2m.ui.widgets.segmented import Segmented
from a2m.ui.widgets.source_picker import SourcePicker
from a2m.ui.widgets.status_pill import StatusPill

ORDER_FIXED = "fixed"
ORDER_RANDOM = "random"
ORDER_OPTIONS: list[tuple[str, str]] = [(ORDER_FIXED, "Fixe"), (ORDER_RANDOM, "Aléatoire")]
PROGRESS_STEPS = 1000  # résolution des barres de progression


class RecordPage(Page):
    """Enregistrement guidé d'une session.

    La page affiche la consigne en cours, étiquette chaque bloc reçu du
    contrôleur via `ProtocolRunner` et l'écrit au fil de l'eau avec
    `SessionWriter`. Elle utilise l'acquisition en cours si elle existe ;
    sinon elle démarre la source choisie et l'arrête en fin de séance.
    Si l'acquisition s'arrête pendant la séance, la session est abandonnée.
    """

    recording_finished = pyqtSignal(object)  # Path du CSV écrit
    recording_cancelled = pyqtSignal(str)  # raison

    def __init__(
        self,
        config: Config,
        controller: AcquisitionController,
        palette: Palette,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Enregistrement", "Protocole guidé et sessions étiquetées", parent)
        self._cfg = config
        self._ctrl = controller
        self._palette = palette
        self._runner: ProtocolRunner | None = None
        self._writer: SessionWriter | None = None
        self._metadata: dict[str, Any] = {}
        self._owns_acquisition = False
        self._last_message = ""

        self._build_actions()
        self._build_body()
        self._reset_preview(config.fs, config.n_channels)
        self.apply_palette(palette)

        self._timer = QTimer(self)
        self._timer.setInterval(config.ui_refresh_ms)
        self._timer.timeout.connect(self._refresh_preview)

        controller.started.connect(self._on_started)
        controller.stopped.connect(self._on_stopped)
        controller.block_ready.connect(self._on_block)
        self._update_form_summary()
        self._show_idle()

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Relit les gestes à chaque affichage (gestes créés dans Mapping doigts)."""
        super().showEvent(event)
        self.refresh_gestures()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_actions(self) -> None:
        self._picker = SourcePicker(self._cfg)
        self.actions.addWidget(self._picker)

        self._start_btn = QPushButton("Démarrer la séance")
        self._start_btn.setObjectName("Primary")
        self._start_btn.clicked.connect(lambda: self.start_recording())
        self.actions.addWidget(self._start_btn)

        self._cancel_btn = QPushButton("Annuler")
        self._cancel_btn.setObjectName("Danger")
        self._cancel_btn.setEnabled(False)
        self._cancel_btn.clicked.connect(self._confirm_cancel)
        self.actions.addWidget(self._cancel_btn)

    def _build_body(self) -> None:
        row = QHBoxLayout()
        row.setSpacing(16)

        side = QVBoxLayout()
        side.setSpacing(12)
        side.setContentsMargins(0, 0, 0, 0)
        side.addWidget(self._build_protocol_card())
        side.addWidget(self._build_notes_card())
        side.addStretch()
        self._side = QWidget()
        self._side.setLayout(side)
        self._side.setFixedWidth(290)
        row.addWidget(self._side)

        main = QVBoxLayout()
        main.setSpacing(16)
        main.addWidget(self._build_cue_card(), stretch=3)
        preview = Card(object_name="PlotCard")
        preview.body.addWidget(self._build_preview())
        main.addWidget(preview, stretch=2)
        row.addLayout(main, stretch=1)

        self.content.addLayout(row, stretch=1)

    def _build_protocol_card(self) -> Card:
        card = Card("Protocole")
        self._gesture_checks: dict[str, QCheckBox] = {}
        self._gesture_box = QVBoxLayout()
        self._gesture_box.setSpacing(6)
        card.body.addLayout(self._gesture_box)
        self.refresh_gestures()

        form = QGridLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        self._gesture_spin = self._seconds_spin(self._cfg.protocol_gesture_s)
        self._rest_spin = self._seconds_spin(self._cfg.protocol_rest_s)
        self._reps_spin = QSpinBox()
        setup_spin_box(self._reps_spin)
        self._reps_spin.setRange(1, 50)
        self._reps_spin.setValue(self._cfg.protocol_reps)
        self._reps_spin.valueChanged.connect(self._update_form_summary)
        for row, (label, field) in enumerate(
            (
                ("Geste", self._gesture_spin),
                ("Repos", self._rest_spin),
                ("Répétitions", self._reps_spin),
            )
        ):
            form.addWidget(QLabel(label), row, 0, Qt.AlignmentFlag.AlignVCenter)
            form.addWidget(field, row, 1)
        form.setColumnStretch(1, 1)
        card.body.addLayout(form)

        order_row = QHBoxLayout()
        order_label = QLabel("Ordre")
        order_row.addWidget(order_label)
        order_row.addStretch()
        current = ORDER_RANDOM if self._cfg.protocol_shuffle else ORDER_FIXED
        self._order = Segmented(ORDER_OPTIONS, current=current)
        self._order.changed.connect(self._update_form_summary)
        order_row.addWidget(self._order)
        card.body.addLayout(order_row)

        self._summary = QLabel()
        self._summary.setObjectName("Muted")
        self._summary.setWordWrap(True)
        card.body.addWidget(self._summary)
        return card

    def _seconds_spin(self, value: float) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        setup_spin_box(spin)
        spin.setRange(1.0, 30.0)
        spin.setSingleStep(0.5)
        spin.setDecimals(1)
        spin.setSuffix(" s")
        spin.setValue(value)
        spin.valueChanged.connect(self._update_form_summary)
        return spin

    def _build_notes_card(self) -> Card:
        card = Card("Placement des électrodes")
        self._notes = QPlainTextEdit()
        self._notes.setPlaceholderText(
            "Ex. : ch1 fléchisseurs, ch2 extenseurs, référence au coude, peau nettoyée…"
        )
        self._notes.setFixedHeight(110)
        card.body.addWidget(self._notes)
        hint = QLabel(f"Dossier : {self._cfg.sessions_dir}")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        card.body.addWidget(hint)
        return card

    def _build_cue_card(self) -> Card:
        card = Card()
        body = card.body
        body.setSpacing(14)

        top = QHBoxLayout()
        self._phase_pill = StatusPill()
        top.addWidget(self._phase_pill)
        top.addStretch()
        self._trial_label = QLabel()
        self._trial_label.setObjectName("Mono")
        top.addWidget(self._trial_label)
        body.addLayout(top)
        body.addStretch()

        self._cue_label = QLabel()
        self._cue_label.setObjectName("CueLabel")
        self._cue_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body.addWidget(self._cue_label)
        self._hint_label = QLabel()
        self._hint_label.setObjectName("CueHint")
        self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint_label.setWordWrap(True)
        body.addWidget(self._hint_label)
        self._countdown_label = QLabel()
        self._countdown_label.setObjectName("CueCountdown")
        self._countdown_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body.addWidget(self._countdown_label)
        self._segment_bar = self._progress_bar()
        body.addWidget(self._segment_bar)
        self._next_label = QLabel()
        self._next_label.setObjectName("Muted")
        self._next_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body.addWidget(self._next_label)
        body.addStretch()

        bottom = QHBoxLayout()
        overall = QLabel("Séance")
        overall.setObjectName("StatLabel")
        bottom.addWidget(overall)
        self._overall_bar = self._progress_bar()
        bottom.addWidget(self._overall_bar, stretch=1)
        self._time_label = QLabel()
        self._time_label.setObjectName("Mono")
        bottom.addWidget(self._time_label)
        body.addLayout(bottom)
        return card

    @staticmethod
    def _progress_bar() -> QProgressBar:
        bar = QProgressBar()
        bar.setRange(0, PROGRESS_STEPS)
        bar.setTextVisible(False)
        bar.setFixedHeight(8)
        return bar

    def _build_preview(self) -> pg.GraphicsLayoutWidget:
        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setMinimumHeight(180)
        self._plots: list[pg.PlotItem] = []
        self._curves: list[pg.PlotDataItem] = []
        ref: pg.PlotItem | None = None
        n = self._cfg.n_channels
        for i in range(n):
            plot: pg.PlotItem = self._glw.addPlot(row=i, col=0)
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            plot.enableAutoRange(axis="y", enable=True)
            plot.setXRange(0.0, self._cfg.display_window_s, padding=0)
            plot.getAxis("left").setStyle(showValues=False)
            plot.getAxis("left").setWidth(12)
            plot.getAxis("bottom").setStyle(showValues=(i == n - 1))
            if ref is not None:
                plot.setXLink(ref)
            else:
                ref = plot
            self._plots.append(plot)
            self._curves.append(plot.plot())
        return self._glw

    # ------------------------------------------------------------------
    # Thème
    # ------------------------------------------------------------------

    def apply_palette(self, palette: Palette) -> None:
        """Recolore l'aperçu du signal."""
        self._palette = palette
        self._glw.setBackground(palette.plot_bg)
        axis_pen = pg.mkPen(palette.border_strong)
        text_pen = pg.mkPen(palette.text_faint)
        for i, (plot, curve) in enumerate(zip(self._plots, self._curves)):
            for name in ("left", "bottom"):
                plot.getAxis(name).setPen(axis_pen)
                plot.getAxis(name).setTextPen(text_pen)
            curve.setPen(pg.mkPen(palette.channel_color(i), width=1))

    # ------------------------------------------------------------------
    # Paramètres
    # ------------------------------------------------------------------

    def refresh_gestures(self) -> None:
        """Gestes proposés : ceux de la configuration et ceux créés dans Mapping doigts.

        Les cases déjà affichées gardent leur état ; un nouveau geste est coché.
        Sans effet pendant une séance.
        """
        if self.is_recording:
            return
        try:
            mapping = load_mapping(self._cfg.mapping_path)
        except (OSError, ValueError):
            mapping = GestureMapping({})
        labels = gesture_list(self._cfg.gestures, mapping, self._cfg.rest_label)
        if labels == list(self._gesture_checks):
            return
        states = {label: c.isChecked() for label, c in self._gesture_checks.items()}
        for check in self._gesture_checks.values():
            self._gesture_box.removeWidget(check)
            check.hide()
            check.deleteLater()
        self._gesture_checks = {}
        for label in labels:
            check = QCheckBox(gesture_name(label))
            check.setChecked(states.get(label, True))
            check.setCursor(Qt.CursorShape.PointingHandCursor)
            check.toggled.connect(self._update_form_summary)
            self._gesture_box.addWidget(check)
            self._gesture_checks[label] = check
        if hasattr(self, "_reps_spin"):
            self._update_form_summary()

    def settings_from_form(self) -> ProtocolSettings:
        """Paramètres de séance saisis ; lève ValueError s'ils sont invalides."""
        gestures = tuple(
            label for label, check in self._gesture_checks.items() if check.isChecked()
        )
        return ProtocolSettings.from_config(
            self._cfg,
            gestures=gestures,
            gesture_s=self._gesture_spin.value(),
            rest_s=self._rest_spin.value(),
            reps=self._reps_spin.value(),
            shuffle=self._order.current() == ORDER_RANDOM,
        )

    def _update_form_summary(self) -> None:
        try:
            s = self.settings_from_form()
        except ValueError as exc:
            self._summary.setText(str(exc))
            self._start_btn.setEnabled(False)
            return
        self._summary.setText(f"{s.n_trials} essais · durée {fmt_duration(s.total_s)}")
        self._start_btn.setEnabled(not self.is_recording)

    # ------------------------------------------------------------------
    # Séance
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        """Vrai pendant une séance."""
        return self._runner is not None and self._runner.is_running

    @property
    def last_message(self) -> str:
        """Dernier message de fin de séance (enregistrée, annulée, erreur)."""
        return self._last_message

    def start_recording(self, settings: ProtocolSettings | None = None) -> bool:
        """Démarre une séance ; renvoie False si elle n'a pas pu démarrer.

        Sans `settings`, les paramètres du formulaire sont utilisés.
        """
        if self.is_recording:
            return False
        try:
            settings = settings or self.settings_from_form()
        except ValueError as exc:
            self._fail(str(exc))
            return False

        source = None
        if self._ctrl.is_running:
            info = self._ctrl.source_info
            assert info is not None
            fs, n_channels, source_label = info.fs, info.n_channels, info.label
        else:
            source = self._picker.create_source()
            if source is None:
                return False
            fs, n_channels, source_label = source.fs, source.n_channels, self._picker.label()

        names = list(self._cfg.channel_names)
        if len(names) != n_channels:
            names = [f"ch{i + 1}" for i in range(n_channels)]
        now = datetime.now()
        try:
            plan = ProtocolPlan(settings, fs)
            writer = SessionWriter(self._cfg.sessions_dir, new_session_id(now), fs, names)
        except (ValueError, OSError) as exc:
            self._fail(f"Impossible de préparer la session : {exc}")
            return False

        self._runner = ProtocolRunner(plan)
        self._writer = writer
        self._metadata = {
            "created_at": now.isoformat(timespec="seconds"),
            "source": source_label,
            "notes": self._notes.toPlainText().strip(),
            "labels": list(plan.label_table),
            "protocol": settings.to_dict(),
        }
        self._runner.start()
        self._set_recording_ui(True)
        self._update_cue()
        if source is not None:
            self._owns_acquisition = True
            self._ctrl.start(source, source_label)
        return True

    def cancel_recording(self, reason: str = "Séance annulée : rien n'a été enregistré.") -> None:
        """Annule la séance en cours et supprime le fichier partiel."""
        if not self.is_recording:
            return
        assert self._runner is not None
        self._runner.cancel()
        if self._writer is not None:
            self._writer.abort()
            self._writer = None
        self._end_session()
        self._last_message = reason
        self._show_message("Annulée", "warn", reason)
        self.recording_cancelled.emit(reason)

    def _confirm_cancel(self) -> None:
        answer = QMessageBox.question(
            self,
            "Annuler la séance",
            "Annuler la séance en cours ? Les données de cette séance seront perdues.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.cancel_recording()

    def _finish(self) -> None:
        assert self._writer is not None
        try:
            path = self._writer.finish(self._metadata)
        except OSError as exc:
            self._writer.abort()
            self._writer = None
            self._end_session()
            self._fail(f"Échec de l'écriture de la session : {exc}")
            return
        self._writer = None
        self._end_session()
        self._last_message = f"Session enregistrée : {path.name}"
        self._show_message("Terminée", "ok", self._last_message)
        self.recording_finished.emit(path)

    def _end_session(self) -> None:
        """Remet la page au repos ; arrête l'acquisition si la page l'avait lancée."""
        self._set_recording_ui(False)
        if self._owns_acquisition:
            self._owns_acquisition = False
            self._ctrl.stop()

    def _fail(self, message: str) -> None:
        self._last_message = message
        self._show_message("Erreur", "error", message)

    # ------------------------------------------------------------------
    # Signaux du contrôleur
    # ------------------------------------------------------------------

    def _on_started(self, info: object) -> None:
        fs = getattr(info, "fs", self._cfg.fs)
        n_channels = getattr(info, "n_channels", self._cfg.n_channels)
        self._reset_preview(fs, n_channels)
        self._picker.setEnabled(False)
        self._timer.start()

    def _on_stopped(self) -> None:
        self._timer.stop()
        self._owns_acquisition = False
        if self.is_recording:
            self.cancel_recording("Acquisition arrêtée pendant la séance : session abandonnée.")
        self._picker.setEnabled(True)

    def _on_block(self, block: object) -> None:
        data = np.asarray(block, dtype=np.float64)
        if data.shape[1] == self._preview.n_channels:
            self._preview.write(data)
        if not self.is_recording:
            return
        assert self._runner is not None and self._writer is not None
        annotation = self._runner.feed(len(data))
        try:
            self._writer.write(data, annotation)
        except (OSError, ValueError) as exc:
            self._runner.cancel()
            self._writer.abort()
            self._writer = None
            self._end_session()
            self._fail(f"Échec de l'écriture : {exc}")
            return
        if self._runner.state is RunnerState.FINISHED:
            self._finish()
        else:
            self._update_cue()

    # ------------------------------------------------------------------
    # Affichage
    # ------------------------------------------------------------------

    def _set_recording_ui(self, recording: bool) -> None:
        self._start_btn.setEnabled(not recording)
        self._cancel_btn.setEnabled(recording)
        self._side.setEnabled(not recording)
        self._picker.setEnabled(not recording and not self._ctrl.is_running)
        if not recording:
            self._update_form_summary()

    def _show_idle(self) -> None:
        self._show_message("Prêt", "neutral", "Réglez le protocole puis démarrez la séance.")

    def _show_message(self, pill: str, kind: str, text: str) -> None:
        self._phase_pill.set_state(pill, kind)
        self._trial_label.setText("")
        self._cue_label.setText(pill if kind != "neutral" else "")
        self._hint_label.setText(text)
        self._countdown_label.setText("")
        self._next_label.setText("")
        self._segment_bar.setValue(0)
        if kind != "ok":
            self._overall_bar.setValue(0)
            self._time_label.setText("")

    def _update_cue(self) -> None:
        assert self._runner is not None
        cue = self._runner.cue()
        self._render_cue(cue)

    def _render_cue(self, cue: Cue) -> None:
        countdown_s = self._cfg.protocol_countdown_s
        upcoming = cue.seconds_to_next_gesture
        if cue.phase is Phase.GESTURE:
            self._phase_pill.set_state("Geste", "ok")
            self._cue_label.setText(gesture_name(cue.label))
            self._hint_label.setText(gesture_hint(cue.label))
            self._countdown_label.setText(f"{fmt_float(cue.segment_remaining_s, 1)} s")
        else:
            imminent = upcoming is not None and upcoming <= countdown_s
            first = cue.trial == 0
            self._phase_pill.set_state(
                "Préparation" if first else "Repos", "warn" if imminent else "neutral"
            )
            self._cue_label.setText("Repos")
            if imminent and cue.next_gesture is not None:
                self._hint_label.setText(f"Préparez-vous : {gesture_name(cue.next_gesture)}")
                self._countdown_label.setText(str(math.ceil(upcoming)))
            else:
                self._hint_label.setText(gesture_hint(cue.label))
                self._countdown_label.setText("")
        if cue.trial > 0:
            reps = self._runner.plan.settings.reps if self._runner else 0
            self._trial_label.setText(f"Essai {cue.trial}/{cue.n_trials} · tour {cue.rep}/{reps}")
        else:
            self._trial_label.setText(f"{cue.n_trials} essais")
        self._next_label.setText(
            f"Ensuite : {gesture_name(cue.next_gesture)}"
            if cue.next_gesture is not None and cue.phase is Phase.GESTURE
            else ""
        )
        self._segment_bar.setValue(int(cue.segment_progress * PROGRESS_STEPS))
        self._overall_bar.setValue(int(cue.progress * PROGRESS_STEPS))
        self._time_label.setText(f"{fmt_duration(cue.elapsed_s)} / {fmt_duration(cue.total_s)}")

    def _reset_preview(self, fs: float, n_channels: int) -> None:
        capacity = int(self._cfg.display_window_s * fs)
        self._preview = RingBuffer(capacity, n_channels)
        self._t_axis = np.linspace(0.0, self._cfg.display_window_s, capacity)

    def _refresh_preview(self) -> None:
        if not self.isVisible():
            return
        snap = self._preview.snapshot()
        for i, curve in enumerate(self._curves):
            if i < snap.shape[1]:
                curve.setData(self._t_axis, snap[:, i])
