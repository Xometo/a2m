"""Page « Signal live » : 4 voies EMG en temps réel, brut, filtré ou les deux."""

import time
from collections import deque
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.dsp import StreamingFilter, magnitude_spectrum, smooth_spectrum_db
from a2m.core.ring_buffer import RingBuffer
from a2m.core.sources.base import DataSource
from a2m.core.sources.csv_replay import CsvReplaySource
from a2m.core.sources.simulated import SimulatedSource
from a2m.ui.acquisition_controller import AcquisitionController, AcquisitionStats, SourceInfo
from a2m.ui.formatting import fmt_duration, fmt_float, fmt_hz, fmt_int
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.segmented import Segmented

SOURCE_SIMULATED = "Simulée"
SOURCE_CSV = "Rejeu CSV"

MODE_RAW = "raw"
MODE_FILTERED = "filtered"
MODE_BOTH = "both"
DISPLAY_MODES: list[tuple[str, str]] = [
    (MODE_RAW, "Brut"),
    (MODE_FILTERED, "Filtré"),
    (MODE_BOTH, "Les deux"),
]

SPECTRUM_DB_RANGE: tuple[float, float] = (-100.0, 0.0)


class LivePage(Page):
    """Affichage live des voies EMG.

    Chaque bloc brut reçu du contrôleur est toujours filtré (filtre causal à
    état), et les deux versions sont accumulées dans des tampons circulaires.
    Le mode d'affichage choisit seulement ce qui est dessiné : changer de mode
    ne touche jamais à l'état du filtre. Un spectre optionnel (FFT) compare
    brut et filtré sur une voie pour vérifier le notch.

    Le rendu est suspendu quand la page n'est pas visible, mais le filtrage
    continue pour garder un état cohérent.
    """

    def __init__(
        self,
        config: Config,
        controller: AcquisitionController,
        palette: Palette,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Signal live", "Visualisation des voies EMG en temps réel", parent)
        self._cfg = config
        self._ctrl = controller
        self._palette = palette
        self._csv_path: Path | None = None
        self._mode = MODE_FILTERED
        self._fs = config.fs
        self._filter: StreamingFilter | None = None
        self._filter_error: str | None = None
        self._fps_times: deque[float] = deque(maxlen=15)
        # Spectres moyennés (dB) : brut, filtré ; None = moyenne à redémarrer.
        self._spectrum_avg: list[np.ndarray | None] = [None, None]
        self._build_filter(config.fs, config.n_channels)
        self._reset_buffers(config.fs, config.n_channels)

        self._build_actions()
        self._build_body()
        self.apply_palette(palette)

        self._timer = QTimer(self)
        self._timer.setInterval(config.ui_refresh_ms)
        self._timer.timeout.connect(self._refresh)

        self._spectrum_timer = QTimer(self)
        self._spectrum_timer.setInterval(config.spectrum_refresh_ms)
        self._spectrum_timer.timeout.connect(self._refresh_spectrum)

        controller.started.connect(self._on_started)
        controller.stopped.connect(self._on_stopped)
        controller.block_ready.connect(self._on_block)
        controller.stats_updated.connect(self._on_stats)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_actions(self) -> None:
        source_label = QLabel("Source")
        source_label.setObjectName("Muted")
        self.actions.addWidget(source_label)

        self._source_combo = QComboBox()
        self._source_combo.addItems([SOURCE_SIMULATED, SOURCE_CSV])
        self._source_combo.currentTextChanged.connect(self._on_source_changed)
        self.actions.addWidget(self._source_combo)

        self._csv_btn = QPushButton("Choisir un CSV…")
        self._csv_btn.setVisible(False)
        self._csv_btn.clicked.connect(self._pick_csv)
        self.actions.addWidget(self._csv_btn)

        self._mode_ctrl = Segmented(DISPLAY_MODES, current=self._mode)
        self._mode_ctrl.changed.connect(self.set_display_mode)
        self.actions.addWidget(self._mode_ctrl)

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
        row = QHBoxLayout()
        row.setSpacing(16)

        main = QVBoxLayout()
        main.setSpacing(16)
        plot_card = Card(object_name="PlotCard")
        plot_card.body.addWidget(self._build_plots())
        main.addWidget(plot_card, stretch=3)
        self._spectrum_card = self._build_spectrum_card()
        self._spectrum_card.setVisible(False)
        main.addWidget(self._spectrum_card, stretch=2)
        row.addLayout(main, stretch=1)

        side = QVBoxLayout()
        side.setSpacing(12)
        side.addWidget(self._build_metrics_card())
        side.addWidget(self._build_filters_card())
        side.addStretch()
        side_widget = QWidget()
        side_widget.setLayout(side)
        side_widget.setFixedWidth(260)
        side.setContentsMargins(0, 0, 0, 0)
        row.addWidget(side_widget)

        self.content.addLayout(row, stretch=1)

    def _build_plots(self) -> pg.GraphicsLayoutWidget:
        self._glw = pg.GraphicsLayoutWidget()
        self._plots: list[pg.PlotItem] = []
        self._raw_curves: list[pg.PlotDataItem] = []
        self._filt_curves: list[pg.PlotDataItem] = []
        ref_plot: pg.PlotItem | None = None
        last = self._cfg.n_channels - 1

        for i in range(self._cfg.n_channels):
            plot: pg.PlotItem = self._glw.addPlot(row=i, col=0)
            plot.setLabel("left", self._channel_name(i))
            plot.setYRange(-1.0, 1.0, padding=0)
            plot.setXRange(0.0, self._cfg.display_window_s, padding=0)
            plot.setMouseEnabled(x=False, y=True)
            plot.hideButtons()
            # Sous-échantillonnage « peak » : garde l'enveloppe EMG, allège le rendu.
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            plot.getAxis("bottom").setStyle(showValues=(i == last))
            if i == last:
                plot.setLabel("bottom", "Temps (s)")
            if ref_plot is not None:
                plot.setXLink(ref_plot)
            else:
                ref_plot = plot
            self._plots.append(plot)
            # Le brut est ajouté en premier : en mode « les deux », le filtré passe devant.
            self._raw_curves.append(plot.plot())
            self._filt_curves.append(plot.plot())
        return self._glw

    def _build_spectrum_card(self) -> Card:
        card = Card("Spectre")
        channel_label = QLabel("Voie")
        channel_label.setObjectName("Muted")
        card.header.addWidget(channel_label)
        self._spectrum_channel = QComboBox()
        self._spectrum_channel.addItems(
            [self._channel_name(i) for i in range(self._cfg.n_channels)]
        )
        self._spectrum_channel.currentIndexChanged.connect(self._on_spectrum_channel_changed)
        card.header.addWidget(self._spectrum_channel)

        self._spectrum_plot = pg.PlotWidget()
        item = self._spectrum_plot.getPlotItem()
        item.setLabel("bottom", "Fréquence (Hz)")
        item.setLabel("left", "Amplitude (dB)")
        item.setYRange(*SPECTRUM_DB_RANGE, padding=0)
        item.setMouseEnabled(x=True, y=True)
        item.hideButtons()
        self._spectrum_legend = item.addLegend(offset=(-10, 10))
        self._spectrum_raw = item.plot(name="Brut")
        self._spectrum_filt = item.plot(name="Filtré")
        self._notch_line = pg.InfiniteLine(angle=90, movable=False)
        item.addItem(self._notch_line)
        self._set_spectrum_axes()
        card.body.addWidget(self._spectrum_plot)
        self._spectrum_plot.setMinimumHeight(180)
        return card

    def _build_metrics_card(self) -> Card:
        card = Card("Acquisition")
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(12)
        self._metric_labels: dict[str, QLabel] = {}
        for idx, (key, label) in enumerate(
            [("fs", "Fréquence"), ("fps", "Rendu"), ("samples", "Échantillons"), ("time", "Durée")]
        ):
            cell = QVBoxLayout()
            cell.setSpacing(2)
            name = QLabel(label.upper())
            name.setObjectName("StatLabel")
            value = QLabel("—")
            value.setObjectName("StatValueSmall")
            cell.addWidget(name)
            cell.addWidget(value)
            grid.addLayout(cell, idx // 2, idx % 2)
            self._metric_labels[key] = value
        card.body.addLayout(grid)
        return card

    def _build_filters_card(self) -> Card:
        card = Card("Filtres")
        cfg = self._cfg
        lines = [
            (
                "Passe-bande",
                f"{fmt_float(cfg.bandpass_low, 0)}–{fmt_float(cfg.bandpass_high, 0)} Hz"
                f" · ordre {cfg.bandpass_order}",
            ),
            ("Notch secteur", f"{fmt_float(cfg.notch_freq, 0)} Hz · Q {fmt_float(cfg.notch_q, 0)}"),
        ]
        for title, detail in lines:
            block = QVBoxLayout()
            block.setSpacing(0)
            block.addWidget(QLabel(title))
            mono = QLabel(detail)
            mono.setObjectName("Mono")
            mono.setWordWrap(True)
            block.addWidget(mono)
            card.body.addLayout(block)
        self._filter_state = QLabel()
        self._filter_state.setObjectName("Muted")
        self._filter_state.setWordWrap(True)
        card.body.addWidget(self._filter_state)

        self._spectrum_check = QCheckBox("Afficher le spectre (FFT)")
        self._spectrum_check.setCursor(Qt.CursorShape.PointingHandCursor)
        self._spectrum_check.toggled.connect(self.set_spectrum_visible)
        card.body.addWidget(self._spectrum_check)
        self._update_filter_state()
        return card

    # ------------------------------------------------------------------
    # Thème
    # ------------------------------------------------------------------

    def apply_palette(self, palette: Palette) -> None:
        """Recolore les graphes (fond, axes, courbes, spectre) selon la palette."""
        self._palette = palette
        self._glw.setBackground(palette.plot_bg)
        axis_pen = pg.mkPen(palette.border_strong)
        text_pen = pg.mkPen(palette.text_faint)
        for plot in self._plots:
            self._style_axes(plot, axis_pen, text_pen)
            plot.showGrid(x=False, y=True, alpha=0.25)
        self._apply_curve_styles()

        self._spectrum_plot.setBackground(palette.plot_bg)
        spectrum_item = self._spectrum_plot.getPlotItem()
        self._style_axes(spectrum_item, axis_pen, text_pen)
        spectrum_item.showGrid(x=True, y=True, alpha=0.2)
        self._spectrum_raw.setPen(pg.mkPen(palette.text_faint, width=1))
        self._spectrum_filt.setPen(pg.mkPen(palette.accent, width=1.5))
        self._notch_line.setPen(pg.mkPen(palette.warning, width=1, style=Qt.PenStyle.DashLine))
        self._spectrum_legend.setLabelTextColor(palette.text_muted)

    @staticmethod
    def _style_axes(plot: pg.PlotItem, axis_pen: object, text_pen: object) -> None:
        for name in ("left", "bottom"):
            axis = plot.getAxis(name)
            axis.setPen(axis_pen)
            axis.setTextPen(text_pen)

    def _apply_curve_styles(self) -> None:
        """Couleurs et visibilité des courbes selon le mode d'affichage.

        En mode « les deux », le brut passe en gris discret derrière le filtré
        coloré ; sinon la courbe affichée prend la couleur de sa voie.
        """
        show_raw = self._mode in (MODE_RAW, MODE_BOTH) or self._filter is None
        show_filt = self._mode in (MODE_FILTERED, MODE_BOTH) and self._filter is not None
        for i, (raw, filt) in enumerate(zip(self._raw_curves, self._filt_curves)):
            color = self._palette.channel_color(i)
            raw_color = self._palette.text_faint if show_filt else color
            raw.setPen(pg.mkPen(raw_color, width=1))
            filt.setPen(pg.mkPen(color, width=1))
            raw.setVisible(show_raw)
            filt.setVisible(show_filt)

    # ------------------------------------------------------------------
    # Contrôles
    # ------------------------------------------------------------------

    @property
    def display_mode(self) -> str:
        """Mode d'affichage courant : `raw`, `filtered` ou `both`."""
        return self._mode

    def set_display_mode(self, mode: str) -> None:
        """Choisit ce qui est dessiné ; l'état du filtre n'est pas modifié."""
        if mode not in {key for key, _ in DISPLAY_MODES}:
            raise ValueError(f"Mode d'affichage inconnu : {mode!r}")
        self._mode = mode
        if self._mode_ctrl.current() != mode:
            self._mode_ctrl.set_current(mode)  # réémet changed → revient ici, sans effet
        self._apply_curve_styles()
        self._update_filter_state()
        self._refresh()

    def set_spectrum_visible(self, visible: bool) -> None:
        """Affiche ou masque le spectre (calculé seulement quand il est visible)."""
        if self._spectrum_check.isChecked() != visible:
            self._spectrum_check.setChecked(visible)
            return  # toggled rappellera cette méthode
        self._spectrum_card.setVisible(visible)
        if visible:
            self._spectrum_avg = [None, None]
            self._spectrum_timer.start()
            self._refresh_spectrum()
        else:
            self._spectrum_timer.stop()

    def start_acquisition(self) -> None:
        """Crée la source choisie et démarre l'acquisition via le contrôleur."""
        source = self._create_source()
        if source is not None:
            self._ctrl.start(source, self._source_combo.currentText())

    def _create_source(self) -> DataSource | None:
        if self._source_combo.currentText() == SOURCE_SIMULATED:
            return SimulatedSource(fs=self._cfg.fs, n_channels=self._cfg.n_channels, seed=None)
        if self._csv_path is None:
            self._pick_csv()
        if self._csv_path is None:
            return None
        try:
            return CsvReplaySource(self._csv_path, replay_speed=1.0, loop=True)
        except Exception as exc:
            QMessageBox.critical(self, "Erreur", f"Impossible d'ouvrir le CSV :\n{exc}")
            return None

    def _on_source_changed(self, text: str) -> None:
        self._csv_btn.setVisible(text == SOURCE_CSV)

    def _pick_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir une session EMG", "", "CSV (*.csv)")
        if path:
            self._csv_path = Path(path)
            self._csv_btn.setText(self._csv_path.name)

    def _build_filter(self, fs: float, n_channels: int) -> None:
        """(Re)construit le filtre pour la fréquence et le nombre de voies de la source.

        Si la conception échoue (ex. CSV à 500 Hz : 450 Hz dépasse Nyquist),
        la page reste utilisable en brut et affiche la raison.
        """
        try:
            self._filter = StreamingFilter(replace(self._cfg, fs=fs, n_channels=n_channels))
            self._filter_error = None
        except ValueError as exc:
            self._filter = None
            self._filter_error = str(exc)

    def _update_filter_state(self) -> None:
        if self._filter is None:
            text = f"Filtre indisponible pour cette source : {self._filter_error}"
        elif self._mode == MODE_RAW:
            text = "Affichage brut (le filtre continue de tourner en arrière-plan)."
        elif self._mode == MODE_BOTH:
            text = "Brut en gris, filtré en couleur."
        else:
            text = f"Filtre causal stable · pôle max {fmt_float(self._filter.max_pole_radius, 4)}."
        self._filter_state.setText(text)

    # ------------------------------------------------------------------
    # Signaux du contrôleur
    # ------------------------------------------------------------------

    def _on_started(self, info: SourceInfo) -> None:
        self._fs = info.fs
        self._build_filter(info.fs, info.n_channels)
        self._reset_buffers(info.fs, info.n_channels)
        self._set_spectrum_axes()
        self._spectrum_avg = [None, None]
        self._apply_curve_styles()
        self._update_filter_state()
        self._fps_times.clear()
        for key in self._metric_labels:
            self._metric_labels[key].setText("—")
        self._timer.start()
        self._set_running(True)

    def _on_stopped(self) -> None:
        self._timer.stop()
        self._set_running(False)
        self._metric_labels["fps"].setText("—")

    def _set_running(self, running: bool) -> None:
        self._start_btn.setEnabled(not running)
        self._stop_btn.setEnabled(running)
        self._source_combo.setEnabled(not running)
        self._csv_btn.setEnabled(not running)

    def _on_block(self, block: object) -> None:
        """Reçoit un bloc brut (thread principal), le filtre et l'ajoute aux tampons."""
        data = np.asarray(block, dtype=np.float64)
        self._raw_ring.write(data)
        if self._filter is not None:
            self._filt_ring.write(self._filter.process(data))

    def _on_stats(self, stats: AcquisitionStats) -> None:
        self._metric_labels["fs"].setText(fmt_hz(stats.measured_fs, decimals=0))
        self._metric_labels["samples"].setText(fmt_int(stats.total_samples))
        self._metric_labels["time"].setText(fmt_duration(stats.elapsed_s))

    # ------------------------------------------------------------------
    # Rendu
    # ------------------------------------------------------------------

    def _reset_buffers(self, fs: float, n_channels: int) -> None:
        capacity = int(self._cfg.display_window_s * fs)
        self._raw_ring = RingBuffer(capacity, n_channels)
        self._filt_ring = RingBuffer(capacity, n_channels)
        self._t_axis = np.linspace(0.0, self._cfg.display_window_s, capacity)

    def _refresh(self) -> None:
        """Redessine les courbes (~30 fps), seulement si la page est visible."""
        if not self.isVisible():
            return
        for curves, ring in (
            (self._raw_curves, self._raw_ring),
            (self._filt_curves, self._filt_ring),
        ):
            if not curves[0].isVisible():
                continue
            snap = ring.snapshot()
            for i, curve in enumerate(curves):
                if i < snap.shape[1]:
                    curve.setData(self._t_axis, snap[:, i])

        now = time.monotonic()
        self._fps_times.append(now)
        if len(self._fps_times) >= 2:
            span = self._fps_times[-1] - self._fps_times[0]
            if span > 0:
                fps = (len(self._fps_times) - 1) / span
                self._metric_labels["fps"].setText(f"{fps:.0f} fps")

    def _set_spectrum_axes(self) -> None:
        self._spectrum_plot.getPlotItem().setXRange(0.0, self._fs / 2.0, padding=0)
        self._notch_line.setValue(self._cfg.notch_freq)

    def _on_spectrum_channel_changed(self, _index: int) -> None:
        self._spectrum_avg = [None, None]
        self._refresh_spectrum()

    def _refresh_spectrum(self) -> None:
        """Calcule, moyenne et dessine le spectre brut et filtré de la voie choisie."""
        if not self._spectrum_card.isVisible():
            return
        channel = self._spectrum_channel.currentIndex()
        n_fft = min(self._cfg.spectrum_n_fft, self._raw_ring.capacity)
        if self._raw_ring.n_samples < n_fft or channel >= self._raw_ring.n_channels:
            return  # pas encore assez de données pour une FFT complète

        alpha = self._cfg.spectrum_smoothing
        rings = (self._raw_ring, self._filt_ring if self._filter is not None else None)
        curves = (self._spectrum_raw, self._spectrum_filt)
        for k, (ring, curve) in enumerate(zip(rings, curves)):
            if ring is None:
                self._spectrum_avg[k] = None
                curve.clear()
                continue
            freqs, db = magnitude_spectrum(ring.snapshot()[-n_fft:, channel], self._fs)
            self._spectrum_avg[k] = smooth_spectrum_db(self._spectrum_avg[k], db, alpha)
            curve.setData(freqs, self._spectrum_avg[k])

    def _channel_name(self, i: int) -> str:
        names = self._cfg.channel_names
        return names[i] if i < len(names) else f"ch{i + 1}"
