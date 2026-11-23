"""Classe de base des pages : en-tête (titre, sous-titre, actions) et contenu."""

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from a2m.ui.theme.palette import Palette


class Page(QWidget):
    """Page avec un en-tête standard.

    Les sous-classes ajoutent leurs actions dans `actions` (à droite du
    titre) et leur contenu dans `content`. Elles redéfinissent
    `apply_palette` si elles dessinent elles-mêmes (graphes, icônes).
    """

    def __init__(self, title: str, subtitle: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Page")

        root = QVBoxLayout(self)
        root.setContentsMargins(32, 28, 32, 28)
        root.setSpacing(20)

        header = QHBoxLayout()
        header.setSpacing(16)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("PageTitle")
        titles.addWidget(self.title_label)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("PageSubtitle")
            titles.addWidget(sub)
        header.addLayout(titles)
        header.addStretch()
        self.actions = QHBoxLayout()
        self.actions.setSpacing(10)
        header.addLayout(self.actions)
        header.setAlignment(self.actions, Qt.AlignmentFlag.AlignVCenter)
        root.addLayout(header)

        self.content = QVBoxLayout()
        self.content.setSpacing(16)
        root.addLayout(self.content, stretch=1)

    def apply_palette(self, palette: Palette) -> None:
        """Applique une nouvelle palette (le QSS est déjà appliqué globalement)."""
