"""Page d'attente pour les fonctionnalités des étapes suivantes."""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QWidget

from a2m.ui.pages.base import Page
from a2m.ui.widgets.card import Card


class PlaceholderPage(Page):
    """Affiche le rôle futur de la page et l'étape de la feuille de route."""

    def __init__(
        self, title: str, description: str, roadmap_step: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(title, f"Prévu à l'étape {roadmap_step} de la feuille de route", parent)
        card = Card("Bientôt disponible")
        text = QLabel(description)
        text.setObjectName("Placeholder")
        text.setWordWrap(True)
        text.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        card.body.addWidget(text)
        self.content.addWidget(card)
        self.content.addStretch()
