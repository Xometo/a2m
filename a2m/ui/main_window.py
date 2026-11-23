"""Fenêtre principale : affichage live 4 voies EMG."""

import time
from collections import deque
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.dsp import StreamingFilter
from a2m.core.ring_buffer import RingBuffer
from a2m.core.sources.csv_replay import CsvReplaySource
from a2m.core.sources.simulated import SimulatedSource
from a2m.ui.acquisition_thread import AcquisitionThread

# Couleurs par voie (RGBA)
_CHANNEL_COLORS = [
    (100, 200, 255),
    (100, 255, 150),
    (255, 180, 80),
    (255, 100, 120),
]


class MainWindow(QMainWindow):
    """Fenêtre principale de l'application A2M.

    Affiche 4 voies EMG en temps réel sur une fenêtre glissante.
    L'acquisition tourne dans un AcquisitionThread ; l'UI ne bloque jamais.
    """

    def __init__(self, config: Config | None = None) -> None:
        super().__init__()
        self._cfg = config or Config()
        self._thread: AcquisitionThread | None = None
        self._csv_path: Path | None = None
        self._fps_times: deque[float] = deque(maxlen=10)
        self._filter = StreamingFilter(self._cfg)

        capacity = int(self._cfg.display_window_s * self._cfg.fs)
        self._ring = RingBuffer(capacity, self._cfg.n_channels)
        self._t_axis = np.linspace(0.0, self._cfg.display_window_s, capacity)

        self.setWindowTitle("A2M — Live EMG")
        self.resize(1100, 700)
        self._build_ui()

    # ------------------------------------------------------------------
    # Construction de l'interface
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        layout.addLayout(self._build_controls())
        layout.addWidget(self._build_plots(), stretch=1)

        self._timer = QTimer(self)
        self._timer.setInterval(33)  # ~30 fps
        self._timer.timeout.connect(self._refresh)

    def _build_controls(self) -> QHBoxLayout:
        bar = QHBoxLayout()

        bar.addWidget(QLabel("Source :"))

        self._source_combo = QComboBox()
        self._source_combo.addItems(["Simulée", "Rejeu CSV"])
        self._source_combo.currentTextChanged.connect(self._on_source_changed)
        bar.addWidget(self._source_combo)

        self._csv_btn = QPushButton("Choisir CSV…")
        self._csv_btn.setVisible(False)
        self._csv_btn.clicked.connect(self._pick_csv)
        bar.addWidget(self._csv_btn)

        self._csv_label = QLabel("(aucun fichier)")
        self._csv_label.setVisible(False)
        bar.addWidget(self._csv_label)

        bar.addStretch()

        self._start_btn = QPushButton("▶  Démarrer")
        self._start_btn.clicked.connect(self._start)
        bar.addWidget(self._start_btn)

        self._stop_btn = QPushButton("■  Arrêter")
        self._stop_btn.setEnabled(False)
        self._stop_btn.clicked.connect(self._stop)
        bar.addWidget(self._stop_btn)

        bar.addStretch()

        self._filter_chk = QCheckBox("Filtré")
        self._filter_chk.stateChanged.connect(self._on_filter_toggled)
        bar.addWidget(self._filter_chk)

        bar.addStretch()

        self._fps_label = QLabel("— fps")
        bar.addWidget(self._fps_label)

        return bar

    def _build_plots(self) -> pg.GraphicsLayoutWidget:
        self._glw = pg.GraphicsLayoutWidget()
        self._curves: list[pg.PlotDataItem] = []
        ref_plot: pg.PlotItem | None = None

        for i in range(self._cfg.n_channels):
            name = self._cfg.channel_names[i] if i < len(self._cfg.channel_names) else f"ch{i + 1}"
            plot: pg.PlotItem = self._glw.addPlot(row=i, col=0)
            plot.setLabel("left", name)
            plot.setYRange(-1.0, 1.0, padding=0)
            plot.setXRange(0.0, self._cfg.display_window_s, padding=0)
            plot.showGrid(x=False, y=True, alpha=0.3)
            plot.getAxis("bottom").setStyle(showValues=(i == self._cfg.n_channels - 1))
            if i == self._cfg.n_channels - 1:
                plot.setLabel("bottom", "Temps (s)")

            if ref_plot is not None:
                plot.setXLink(ref_plot)
            else:
                ref_plot = plot

            pen = pg.mkPen(color=_CHANNEL_COLORS[i % len(_CHANNEL_COLORS)], width=1)
            curve = plot.plot(pen=pen)
            self._curves.append(curve)

        return self._glw

    # ------------------------------------------------------------------
    # Contrôles
    # ------------------------------------------------------------------

    def _on_source_changed(self, text: str) -> None:
        is_csv = text == "Rejeu CSV"
        self._csv_btn.setVisible(is_csv)
        self._csv_label.setVisible(is_csv)

    def _pick_csv(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir une session EMG", "", "CSV (*.csv)")
        if path:
            self._csv_path = Path(path)
            self._csv_label.setText(self._csv_path.name)

    def _start(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return

        source_name = self._source_combo.currentText()

        if source_name == "Simulée":
            source = SimulatedSource(
                fs=self._cfg.fs,
                n_channels=self._cfg.n_channels,
                seed=None,  # non reproductible en mode live
            )
        else:
            if self._csv_path is None:
                self._pick_csv()
            if self._csv_path is None:
                return
            try:
                source = CsvReplaySource(self._csv_path, replay_speed=1.0, loop=True)
            except Exception as exc:
                QMessageBox.critical(self, "Erreur", f"Impossible d'ouvrir le CSV :\n{exc}")
                return

        # Réinitialise le buffer pour la nouvelle acquisition
        capacity = int(self._cfg.display_window_s * source.fs)
        self._ring = RingBuffer(capacity, source.n_channels)
        self._t_axis = np.linspace(0.0, self._cfg.display_window_s, capacity)

        self._filter.reset()

        self._thread = AcquisitionThread(source, block_size=50)
        self._thread.block_ready.connect(self._on_block)
        self._thread.source_exhausted.connect(self._stop)
        self._thread.finished.connect(self._on_thread_finished)
        self._thread.start()

        self._timer.start()
        self._fps_times.clear()
        self._start_btn.setEnabled(False)
        self._stop_btn.setEnabled(True)
        self._source_combo.setEnabled(False)

    def _stop(self) -> None:
        if self._thread is not None:
            self._thread.requestInterruption()
            self._thread.wait(2000)
        self._timer.stop()
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._source_combo.setEnabled(True)

    def _on_thread_finished(self) -> None:
        self._start_btn.setEnabled(True)
        self._stop_btn.setEnabled(False)
        self._source_combo.setEnabled(True)

    # ------------------------------------------------------------------
    # Boucle de rendu
    # ------------------------------------------------------------------

    def _on_filter_toggled(self) -> None:
        """Remet l'état à zéro lors du basculement pour éviter une discontinuité."""
        self._filter.reset()

    def _on_block(self, block: object) -> None:
        """Reçoit un bloc numpy depuis l'AcquisitionThread (main thread)."""
        data = np.asarray(block, dtype=np.float64)
        if self._filter_chk.isChecked():
            data = self._filter.process(data)
        self._ring.write(data)

    def _refresh(self) -> None:
        """Met à jour l'affichage (~30 fps)."""
        snap = self._ring.snapshot()
        for i, curve in enumerate(self._curves):
            if i < snap.shape[1]:
                curve.setData(self._t_axis, snap[:, i])

        now = time.monotonic()
        self._fps_times.append(now)
        if len(self._fps_times) >= 2:
            fps = (len(self._fps_times) - 1) / (self._fps_times[-1] - self._fps_times[0])
            self._fps_label.setText(f"{fps:.0f} fps")

    # ------------------------------------------------------------------
    # Fermeture propre
    # ------------------------------------------------------------------

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """Arrête le thread avant de fermer la fenêtre."""
        self._stop()
        super().closeEvent(event)
