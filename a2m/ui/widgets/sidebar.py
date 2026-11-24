"""Barre latérale : marque, navigation, état de la source."""

from dataclasses import dataclass

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from a2m.ui.branding import logo_pixmap
from a2m.ui.icons import make_icon
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.status_pill import StatusPill

LOGO_SIZE = 44  # côté du logo en pixels logiques


@dataclass(frozen=True)
class NavItem:
    """Entrée de navigation : clé de page, libellé, nom d'icône."""

    key: str
    label: str
    icon: str


class Sidebar(QFrame):
    """Navigation principale de l'application.

    Émet `page_selected(key)` quand l'utilisateur clique une entrée.
    """

    page_selected = pyqtSignal(str)

    def __init__(self, items: list[NavItem], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(232)
        self._items = items

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 20, 12, 16)
        layout.setSpacing(2)

        layout.addLayout(self._build_brand())
        layout.addSpacing(20)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QPushButton] = {}
        for item in items:
            btn = QPushButton(item.label)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setIconSize(QSize(18, 18))
            btn.clicked.connect(lambda _checked, k=item.key: self.page_selected.emit(k))
            self._group.addButton(btn)
            self._buttons[item.key] = btn
            layout.addWidget(btn)

        layout.addStretch()
        layout.addWidget(self._build_source_box())

    # ------------------------------------------------------------------

    def _build_brand(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 0, 0)
        row.setSpacing(10)
        self._logo = QLabel()
        self._logo.setFixedSize(LOGO_SIZE, LOGO_SIZE)
        self._logo.setToolTip("A2M — À deux mains")
        row.addWidget(self._logo)
        texts = QVBoxLayout()
        texts.setSpacing(0)
        title = QLabel("A2M")
        title.setObjectName("BrandTitle")
        subtitle = QLabel("Banc d'essai EMG")
        subtitle.setObjectName("BrandSubtitle")
        texts.addWidget(title)
        texts.addWidget(subtitle)
        row.addLayout(texts)
        row.addStretch()
        return row

    def _build_source_box(self) -> QFrame:
        box = QFrame()
        box.setObjectName("SourceBox")
        inner = QVBoxLayout(box)
        inner.setContentsMargins(12, 12, 12, 12)
        inner.setSpacing(6)
        self._source_pill = StatusPill("Arrêtée", "neutral")
        self._source_detail = QLabel("Aucune source active")
        self._source_detail.setObjectName("StatSub")
        self._source_detail.setWordWrap(True)
        inner.addWidget(self._source_pill)
        inner.addWidget(self._source_detail)
        return box

    # ------------------------------------------------------------------

    def set_current(self, key: str) -> None:
        """Coche l'entrée `key` sans émettre `page_selected`."""
        self._buttons[key].setChecked(True)

    def current(self) -> str:
        """Clé de l'entrée cochée."""
        for key, btn in self._buttons.items():
            if btn.isChecked():
                return key
        return ""

    def set_source_status(self, text: str, kind: str, detail: str) -> None:
        """Met à jour l'encart d'état de la source en bas de la barre."""
        self._source_pill.set_state(text, kind)
        self._source_detail.setText(detail)

    def apply_palette(self, palette: Palette) -> None:
        """Colore les icônes en teinte d'accent (style Apple) et affiche le logo."""
        for item in self._items:
            self._buttons[item.key].setIcon(make_icon(item.icon, palette.accent))
        self._logo.setPixmap(logo_pixmap(LOGO_SIZE, self.devicePixelRatioF()))
