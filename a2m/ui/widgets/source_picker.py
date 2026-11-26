"""Choix de la source de données : simulée, rejeu d'un CSV ou MuscleBIT."""

from pathlib import Path

from PyQt6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.sources.base import DataSource
from a2m.core.sources.csv_replay import CsvReplaySource
from a2m.core.sources.muscle_bit import MuscleBitSource
from a2m.core.sources.simulated import SimulatedSource

SOURCE_SIMULATED = "Simulée"
SOURCE_CSV = "Rejeu CSV"
SOURCE_MUSCLE_BIT = "MuscleBIT"
DEFAULT_SOURCE = SOURCE_MUSCLE_BIT  # matériel disponible : source choisie à l'ouverture


class SourcePicker(QWidget):
    """Liste déroulante des sources et bouton de choix du CSV.

    `create_source()` fabrique une source neuve (non démarrée) ; le
    démarrage reste du ressort de l'`AcquisitionController`.
    """

    def __init__(self, config: Config, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._cfg = config
        self._csv_path: Path | None = None

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        label = QLabel("Source")
        label.setObjectName("Muted")
        layout.addWidget(label)

        self.combo = QComboBox()
        self.combo.addItems([SOURCE_MUSCLE_BIT, SOURCE_SIMULATED, SOURCE_CSV])
        self.combo.setCurrentText(DEFAULT_SOURCE)
        self.combo.currentTextChanged.connect(self._on_source_changed)
        layout.addWidget(self.combo)

        self.csv_button = QPushButton("Choisir un CSV…")
        self.csv_button.setVisible(False)
        self.csv_button.clicked.connect(self.pick_csv)
        layout.addWidget(self.csv_button)

    def label(self) -> str:
        """Libellé de la source choisie."""
        return self.combo.currentText()

    def create_source(self) -> DataSource | None:
        """Crée la source choisie ; None si l'utilisateur abandonne ou en cas d'erreur."""
        if self.combo.currentText() == SOURCE_SIMULATED:
            return SimulatedSource(fs=self._cfg.fs, n_channels=self._cfg.n_channels, seed=None)
        if self.combo.currentText() == SOURCE_MUSCLE_BIT:
            return MuscleBitSource(
                address=self._cfg.muscle_bit_address,
                fs=self._cfg.fs,
                ports=self._cfg.muscle_bit_ports,
                plux_dir=self._cfg.plux_dir,
                timeout_s=self._cfg.muscle_bit_timeout_s,
            )
        if self._csv_path is None:
            self.pick_csv()
        if self._csv_path is None:
            return None
        try:
            return CsvReplaySource(self._csv_path, replay_speed=1.0, loop=True)
        except Exception as exc:
            QMessageBox.critical(self, "Erreur", f"Impossible d'ouvrir le CSV :\n{exc}")
            return None

    def set_csv(self, path: Path) -> None:
        """Choisit la source « Rejeu CSV » avec le fichier `path`."""
        self._csv_path = Path(path)
        self.csv_button.setText(self._csv_path.name)
        self.combo.setCurrentText(SOURCE_CSV)

    def pick_csv(self) -> None:
        """Ouvre le sélecteur de fichier CSV."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Ouvrir une session EMG", str(self._cfg.sessions_dir), "CSV (*.csv)"
        )
        if path:
            self._csv_path = Path(path)
            self.csv_button.setText(self._csv_path.name)

    def _on_source_changed(self, text: str) -> None:
        self.csv_button.setVisible(text == SOURCE_CSV)
