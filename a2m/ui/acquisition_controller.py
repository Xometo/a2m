"""Contrôleur d'acquisition partagé par toutes les pages."""

import time
from dataclasses import dataclass

from PyQt6.QtCore import QObject, QTimer, pyqtSignal

from a2m.core.config import Config
from a2m.core.rate_meter import RateMeter
from a2m.core.sources.base import DataSource
from a2m.ui.acquisition_thread import AcquisitionThread


@dataclass(frozen=True)
class SourceInfo:
    """Description de la source active."""

    label: str
    fs: float
    n_channels: int


@dataclass(frozen=True)
class AcquisitionStats:
    """Statistiques d'acquisition publiées une fois par seconde."""

    measured_fs: float | None
    total_samples: int
    elapsed_s: float
    lost_samples: int = 0  # perdus en transmission et comblés par la source


class AcquisitionController(QObject):
    """Possède le thread d'acquisition ; les pages s'abonnent à ses signaux.

    Une seule acquisition à la fois, quelle que soit la page affichée :
    changer de page ne relance jamais la source.
    """

    started = pyqtSignal(object)  # SourceInfo ; la source se connecte (peut durer)
    connected = pyqtSignal()  # la source a démarré : les données arrivent
    stopped = pyqtSignal()
    block_ready = pyqtSignal(object)  # ndarray(block_size, n_channels), données brutes
    stats_updated = pyqtSignal(object)  # AcquisitionStats
    failed = pyqtSignal(str)  # erreur de la source ; `stopped` suit

    def __init__(self, config: Config, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._cfg = config
        self._thread: AcquisitionThread | None = None
        self._info: SourceInfo | None = None
        self._source: DataSource | None = None
        self._connected = False
        self._meter = RateMeter(window_s=2.0)
        self._t_start = 0.0
        self._stats_timer = QTimer(self)
        self._stats_timer.setInterval(1000)
        self._stats_timer.timeout.connect(self._publish_stats)

    @property
    def is_running(self) -> bool:
        """Vrai si une acquisition est en cours."""
        return self._thread is not None and self._thread.isRunning()

    @property
    def is_connected(self) -> bool:
        """Vrai une fois la source démarrée (connexion établie)."""
        return self.is_running and self._connected

    @property
    def source_info(self) -> SourceInfo | None:
        """Source active, ou None à l'arrêt."""
        return self._info

    def start(self, source: DataSource, label: str) -> None:
        """Démarre l'acquisition sur `source` (non démarrée). Sans effet si déjà active."""
        if self.is_running:
            return
        self._info = SourceInfo(label=label, fs=source.fs, n_channels=source.n_channels)
        self._source = source
        self._connected = False
        self._meter.reset()
        self._t_start = time.monotonic()

        thread = AcquisitionThread(source, block_size=self._cfg.acquisition_block_size)
        thread.block_ready.connect(self._on_block)
        thread.source_exhausted.connect(self.stop)
        thread.failed.connect(self.failed)
        thread.source_started.connect(self._on_source_started)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread

        self.started.emit(self._info)
        thread.start()

    def stop(self) -> None:
        """Demande l'arrêt du thread et attend sa fin (2 s au plus)."""
        if self._thread is not None:
            self._thread.requestInterruption()
            self._thread.wait(2000)

    def _on_source_started(self) -> None:
        if self.sender() is not self._thread:
            return
        self._connected = True
        self._meter.reset()
        self._t_start = time.monotonic()  # la durée compte depuis la connexion
        self._stats_timer.start()
        self.connected.emit()

    def _on_block(self, block: object) -> None:
        n = len(block)  # type: ignore[arg-type]
        self._meter.add(n, time.monotonic())
        self.block_ready.emit(block)

    def _on_thread_finished(self) -> None:
        if self.sender() is not self._thread:
            return  # fin tardive d'un ancien thread
        self._stats_timer.stop()
        if self._connected:
            self._publish_stats()
        self._connected = False
        self._thread = None
        self._info = None
        self._source = None
        self.stopped.emit()

    def _publish_stats(self) -> None:
        now = time.monotonic()
        self.stats_updated.emit(
            AcquisitionStats(
                measured_fs=self._meter.rate(now),
                total_samples=self._meter.total_samples,
                elapsed_s=now - self._t_start,
                lost_samples=self._source.lost_samples if self._source is not None else 0,
            )
        )
