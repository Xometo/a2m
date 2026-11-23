"""Barre latérale : marque, navigation, état de la source, bascule de thème."""

from dataclasses import dataclass

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from a2m.ui.icons import make_icon, render_pixmap
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.status_pill import StatusPill


@dataclass(frozen=True)
class NavItem:
    """Entrée de navigation : clé de page, libellé, nom d'icône."""

    key: str
    label: str
    icon: str


class Sidebar(QFrame):
    """Navigation principale de l'application.

    Émet `page_selected(key)` quand l'utilisateur clique une entrée et
    `theme_toggle_requested()` pour la bascule clair/sombre.
    """

    page_selected = pyqtSignal(str)
    theme_toggle_requested = pyqtSignal()

    def __init__(self, items: list[NavItem], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Sidebar")
        self.setFixedWidth(232)
        self._items = items

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 20, 14, 16)
        layout.setSpacing(4)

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
        layout.addSpacing(8)

        self._theme_btn = QPushButton()
        self._theme_btn.setObjectName("NavButton")
        self._theme_btn.setIconSize(QSize(18, 18))
        self._theme_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._theme_btn.clicked.connect(self.theme_toggle_requested)
        layout.addWidget(self._theme_btn)

    # ------------------------------------------------------------------

    def _build_brand(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(8, 0, 0, 0)
        row.setSpacing(10)
        self._logo = QLabel()
        self._logo.setFixedSize(30, 30)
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
        self._source_detail.setObjectName("Mono")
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
        """Recolore les icônes et le logo pour la palette donnée."""
        for item in self._items:
            self._buttons[item.key].setIcon(
                make_icon(item.icon, palette.text_muted, checked_color=palette.accent)
            )
        is_dark = palette.name == "dark"
        self._theme_btn.setText("Thème clair" if is_dark else "Thème sombre")
        self._theme_btn.setIcon(make_icon("sun" if is_dark else "moon", palette.text_muted))
        self._theme_btn.setToolTip("Basculer entre thème clair et sombre")
        self._logo.setPixmap(self._logo_pixmap(palette))

    def _logo_pixmap(self, palette: Palette) -> QPixmap:
        size = 30
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap(int(size * ratio), int(size * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(palette.accent))
        painter.drawRoundedRect(0, 0, size, size, 8, 8)
        glyph = render_pixmap("logo", palette.accent_text, size=22, stroke_width=2.2)
        painter.drawPixmap(4, 4, glyph)
        painter.end()
        return pixmap
