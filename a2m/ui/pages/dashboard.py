"""Page « Tableau de bord » : état de l'acquisition et blocs de suivi."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QWidget

from a2m.core.config import Config
from a2m.ui.acquisition_controller import AcquisitionController, AcquisitionStats, SourceInfo
from a2m.ui.formatting import fmt_duration, fmt_float, fmt_hz, fmt_int
from a2m.ui.pages.base import Page
from a2m.ui.widgets.card import Card, StatCard
from a2m.ui.widgets.status_pill import StatusPill


class DashboardPage(Page):
    """Vue d'ensemble : source, débit mesuré, volume reçu, modèle actif.

    Les blocs de suivi (précision LOSO, couverture des gestes) sont
    affichés vides tant que les étapes correspondantes ne sont pas faites.
    """

    navigate_requested = pyqtSignal(str)  # clé de page

    def __init__(
        self, config: Config, controller: AcquisitionController, parent: QWidget | None = None
    ) -> None:
        super().__init__("Tableau de bord", "Vue d'ensemble du banc d'essai", parent)
        self._cfg = config

        live_btn = QPushButton("Ouvrir le signal live")
        live_btn.clicked.connect(lambda: self.navigate_requested.emit("live"))
        self.actions.addWidget(live_btn)

        rec_btn = QPushButton("Nouvelle session")
        rec_btn.setObjectName("Primary")
        rec_btn.clicked.connect(lambda: self.navigate_requested.emit("record"))
        self.actions.addWidget(rec_btn)

        self._build_stats()
        self._build_tracking()
        self.content.addStretch()

        controller.started.connect(self._on_started)
        controller.stopped.connect(self._on_stopped)
        controller.stats_updated.connect(self._on_stats)
        self._on_stopped()

    def _build_stats(self) -> None:
        grid = QGridLayout()
        grid.setSpacing(16)
        self.source_card = StatCard("Source")
        self._source_pill = StatusPill()
        self.source_card.body.insertWidget(0, self._source_pill)
        self.fs_card = StatCard("Fréquence mesurée")
        self.samples_card = StatCard("Échantillons reçus")
        self.model_card = StatCard("Modèle actif", "—", "Aucun modèle entraîné (étape 6)")
        for col, card in enumerate(
            [self.source_card, self.fs_card, self.samples_card, self.model_card]
        ):
            grid.addWidget(card, 0, col)
            grid.setColumnStretch(col, 1)
        self.content.addLayout(grid)

    def _build_tracking(self) -> None:
        row = QHBoxLayout()
        row.setSpacing(16)
        for title, text in [
            (
                "Précision LOSO par version de modèle",
                "La courbe de précision (validation par session) apparaîtra ici "
                "après les premiers entraînements (étape 6).",
            ),
            (
                "Couverture des gestes",
                "Le tableau gestes × sessions, avec le nombre de répétitions, "
                "apparaîtra ici après les premiers enregistrements (étape 5).",
            ),
        ]:
            card = Card(title)
            label = QLabel(text)
            label.setObjectName("Placeholder")
            label.setWordWrap(True)
            card.body.addWidget(label)
            card.body.addStretch()
            card.setMinimumHeight(160)
            row.addWidget(card, stretch=1)
        self.content.addLayout(row)

    # ------------------------------------------------------------------

    def _on_started(self, info: SourceInfo) -> None:
        self._source_pill.set_state("En cours", "ok")
        self.source_card.set_value(
            info.label, f"{info.n_channels} voies · {fmt_float(info.fs, 0)} Hz nominal"
        )
        self.fs_card.set_value("—", "Mesure en cours…")
        self.samples_card.set_value("0", "Durée 00:00:00")

    def _on_stopped(self) -> None:
        self._source_pill.set_state("Arrêtée", "neutral")
        self.source_card.set_value("Aucune", "Démarrez une source depuis le signal live")
        if self.fs_card.value_text() == "—":
            self.fs_card.set_value("—", "Aucune acquisition en cours")
        if self.samples_card.value_text() == "—":
            self.samples_card.set_value("—", "Depuis le dernier démarrage")

    def _on_stats(self, stats: AcquisitionStats) -> None:
        self.fs_card.set_value(fmt_hz(stats.measured_fs), "Moyenne glissante sur 2 s")
        self.samples_card.set_value(
            fmt_int(stats.total_samples), f"Durée {fmt_duration(stats.elapsed_s)}"
        )
