"""Petit « i » cerclé : survolé, il explique une notion technique en mots simples."""

from __future__ import annotations

from html import escape

from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QToolTip, QWidget

SIZE = 16


def tip_html(title: str, text: str) -> str:
    """Info-bulle en texte riche (retour à la ligne automatique) : titre en gras puis texte.

    Les paragraphes du texte sont séparés par une ligne vide.
    """
    paragraphs = "".join(
        f"<p style='margin-top:6px'>{escape(p.strip())}</p>"
        for p in text.split("\n\n")
        if p.strip()
    )
    return f"<p><b>{escape(title)}</b></p>{paragraphs}"


class InfoTip(QLabel):
    """« i » à placer à côté d'un libellé ; l'explication s'affiche dès le survol."""

    def __init__(self, title: str, text: str, parent: QWidget | None = None) -> None:
        super().__init__("i", parent)
        self.setObjectName("InfoTip")
        self.setFixedSize(SIZE, SIZE)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.WhatsThisCursor)
        self.title = title
        self.text_body = text
        self.setToolTip(tip_html(title, text))

    def enterEvent(self, event) -> None:  # type: ignore[override]
        """Affiche l'explication tout de suite, sans le délai habituel des info-bulles."""
        super().enterEvent(event)
        QToolTip.showText(self.mapToGlobal(QPoint(SIZE, SIZE)), self.toolTip(), self)


def with_info(label: QWidget, tip: InfoTip) -> QWidget:
    """Libellé suivi de son « i », dans un conteneur sans marge."""
    box = QWidget()
    layout = QHBoxLayout(box)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    layout.addWidget(label)
    layout.addWidget(tip, alignment=Qt.AlignmentFlag.AlignVCenter)
    layout.addStretch()
    return box
