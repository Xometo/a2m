"""Page « Signal live » : 4 voies EMG en temps réel, brut ou filtré."""

import time
from collections import deque
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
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
from a2m.core.dsp import StreamingFilter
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


class LivePage(Page):
    """Affichage live des voies EMG.

    Reçoit les blocs bruts du contrôleur d'acquisition, les filtre si
    demandé (filtre causal à état) et les accumule dans un tampon circulaire
    affiché à ~30 fps. Le rendu est suspendu quand la page n'est pas visible,
    mais le filtrage continue pour garder un état cohérent.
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
        self._filtered = True
        self._filter = StreamingFilter(config)
        self._fps_times: deque[float] = deque(maxlen=15)
        self._n_channels = config.n_channels
        self._reset_buffer(config.fs, config.n_channels)

        self._build_actions()
        self._build_body()
        self.apply_palette(palette)

        self._timer = QTimer(self)
        self._timer.setInterval(config.ui_refresh_ms)
        self._timer.timeout.connect(self._refresh)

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

        self._mode = Segmented([("raw", "Brut"), ("filtered", "Filtré")], current="filtered")
        self._mode.changed.connect(self._on_mode_changed)
        self.actions.addWidget(self._mode)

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

        plot_card = Card(object_name="PlotCard")
        plot_card.body.addWidget(self._build_plots())
        row.addWidget(plot_card, stretch=1)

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
        self._curves: list[pg.PlotDataItem] = []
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
            self._curves.append(plot.plot())
        return self._glw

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
                f"{fmt_float(cfg.bandpass_low, 0)}–{fmt_float(cfg.bandpass_high, 0)} Hz",
            ),
            ("Notch secteur", f"{fmt_float(cfg.notch_freq, 0)} Hz · Q {fmt_float(cfg.notch_q, 0)}"),
        ]
        for title, detail in lines:
            block = QVBoxLayout()
            block.setSpacing(0)
            block.addWidget(QLabel(title))
            mono = QLabel(detail)
            mono.setObjectName("Mono")
            block.addWidget(mono)
            card.body.addLayout(block)
        self._filter_state = QLabel()
        self._filter_state.setObjectName("Muted")
        self._filter_state.setWordWrap(True)
        card.body.addWidget(self._filter_state)
        self._update_filter_state()
        return card

    # ------------------------------------------------------------------
    # Thème
    # ------------------------------------------------------------------

    def apply_palette(self, palette: Palette) -> None:
        """Recolore les graphes (fond, axes, courbes) selon la palette."""
        self._palette = palette
        self._glw.setBackground(palette.plot_bg)
        axis_pen = pg.mkPen(palette.border_strong)
        for i, plot in enumerate(self._plots):
            for name in ("left", "bottom"):
                axis = plot.getAxis(name)
                axis.setPen(axis_pen)
                axis.setTextPen(pg.mkPen(palette.text_faint))
            plot.showGrid(x=False, y=True, alpha=0.25)
            self._curves[i].setPen(pg.mkPen(palette.channel_color(i), width=1))

    # ------------------------------------------------------------------
    # Contrôles
    # ------------------------------------------------------------------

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

    def _on_mode_changed(self, key: str) -> None:
        """Remet l'état du filtre à zéro pour éviter une discontinuité."""
        self._filtered = key == "filtered"
        self._filter.reset()
        self._update_filter_state()

    def _update_filter_state(self) -> None:
        self._filter_state.setText(
            "Filtres appliqués à l'affichage."
            if self._filtered
            else "Affichage brut : filtres désactivés."
        )

    # ------------------------------------------------------------------
    # Signaux du contrôleur
    # ------------------------------------------------------------------

    def _on_started(self, info: SourceInfo) -> None:
        self._reset_buffer(info.fs, info.n_channels)
        self._filter.reset()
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
        """Reçoit un bloc brut (thread principal) et l'ajoute au tampon."""
        data = np.asarray(block, dtype=np.float64)
        if self._filtered:
            data = self._filter.process(data)
        self._ring.write(data)

    def _on_stats(self, stats: AcquisitionStats) -> None:
        self._metric_labels["fs"].setText(fmt_hz(stats.measured_fs, decimals=0))
        self._metric_labels["samples"].setText(fmt_int(stats.total_samples))
        self._metric_labels["time"].setText(fmt_duration(stats.elapsed_s))

    # ------------------------------------------------------------------
    # Rendu
    # ------------------------------------------------------------------

    def _reset_buffer(self, fs: float, n_channels: int) -> None:
        capacity = int(self._cfg.display_window_s * fs)
        self._ring = RingBuffer(capacity, n_channels)
        self._t_axis = np.linspace(0.0, self._cfg.display_window_s, capacity)

    def _refresh(self) -> None:
        """Redessine les courbes (~30 fps), seulement si la page est visible."""
        if not self.isVisible():
            return
        snap = self._ring.snapshot()
        for i, curve in enumerate(self._curves):
            if i < snap.shape[1]:
                curve.setData(self._t_axis, snap[:, i])

        now = time.monotonic()
        self._fps_times.append(now)
        if len(self._fps_times) >= 2:
            span = self._fps_times[-1] - self._fps_times[0]
            if span > 0:
                fps = (len(self._fps_times) - 1) / span
                self._metric_labels["fps"].setText(f"{fps:.0f} fps")

    def _channel_name(self, i: int) -> str:
        names = self._cfg.channel_names
        return names[i] if i < len(names) else f"ch{i + 1}"
