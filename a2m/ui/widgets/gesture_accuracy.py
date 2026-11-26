"""Précision attendue par geste : une ligne par geste, barre graduée et verdict."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.status_pill import StatusPill

PILL_WIDTH = 104
VERDICTS = {"ok": "Fiable", "warn": "Moyen", "error": "Fragile", "neutral": "À mesurer"}


@dataclass(frozen=True)
class GestureRow:
    """Ce qu'affiche une ligne."""

    gesture: str  # étiquette
    name: str  # libellé affiché
    recall: float | None  # None : pas d'estimation
    level: str  # "ok", "warn", "error" ou "neutral"
    detail: str  # confusion principale, ou raison de l'absence d'estimation
    volume: str  # répétitions et sessions


class ScoreBar(QWidget):
    """Barre de précision 0-100 % avec les seuils « moyen » et « fiable » marqués."""

    HEIGHT = 8

    def __init__(self, palette: Palette, thresholds: tuple[float, float]) -> None:
        super().__init__()
        self.setFixedHeight(self.HEIGHT + 6)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._palette = palette
        self._thresholds = thresholds
        self._value: float | None = None
        self._level = "neutral"

    @property
    def value(self) -> float | None:
        """Valeur affichée (0 à 1), None si vide."""
        return self._value

    def set_value(self, value: float | None, level: str) -> None:
        """Change la valeur et la couleur (état)."""
        self._value = None if value is None else min(max(value, 0.0), 1.0)
        self._level = level
        self.update()

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs de la barre."""
        self._palette = palette
        self.update()

    def _fill_color(self) -> QColor:
        p = self._palette
        return QColor(
            {"ok": p.success, "warn": p.warning, "error": p.danger}.get(self._level, p.text_faint)
        )

    def paintEvent(self, event) -> None:  # type: ignore[override]
        """Rail, remplissage arrondi, puis graduations des seuils."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        top = (self.height() - self.HEIGHT) / 2
        radius = self.HEIGHT / 2
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(self._palette.control))
        painter.drawRoundedRect(QRectF(0, top, w, self.HEIGHT), radius, radius)
        if self._value:
            painter.setBrush(self._fill_color())
            fill = max(self.HEIGHT, w * self._value)
            painter.drawRoundedRect(QRectF(0, top, fill, self.HEIGHT), radius, radius)
        pen = QPen(QColor(self._palette.surface))
        pen.setWidthF(2.0)
        painter.setPen(pen)
        for t in self._thresholds:
            x = w * t
            painter.drawLine(int(x), int(top), int(x), int(top + self.HEIGHT))
        painter.end()


class GestureRowWidget(QWidget):
    """Nom, pourcentage et verdict ; barre ; confusion principale et volume."""

    def __init__(self, palette: Palette, thresholds: tuple[float, float]) -> None:
        super().__init__()
        grid = QGridLayout(self)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        self.name_label = QLabel()
        self.name_label.setObjectName("GestureRowName")
        grid.addWidget(self.name_label, 0, 0)
        self.percent_label = QLabel()
        self.percent_label.setObjectName("GestureRowValue")
        self.percent_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(self.percent_label, 0, 1)
        self.pill = StatusPill()
        self.pill.setFixedWidth(PILL_WIDTH)  # pourcentages alignés quel que soit le verdict
        self.pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        grid.addWidget(self.pill, 0, 2, Qt.AlignmentFlag.AlignRight)
        self.bar = ScoreBar(palette, thresholds)
        grid.addWidget(self.bar, 1, 0, 1, 3)
        self.detail_label = QLabel()
        self.detail_label.setObjectName("Muted")
        grid.addWidget(self.detail_label, 2, 0, 1, 2)
        self.volume_label = QLabel()
        self.volume_label.setObjectName("Muted")
        self.volume_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        grid.addWidget(self.volume_label, 2, 2)
        grid.setColumnStretch(0, 1)

    def set_row(self, row: GestureRow) -> None:
        """Affiche une ligne."""
        self.name_label.setText(row.name)
        self.percent_label.setText("—" if row.recall is None else f"{100 * row.recall:.0f} %")
        self.pill.set_state(VERDICTS[row.level], row.level)
        self.bar.set_value(row.recall, row.level)
        self.detail_label.setText(row.detail)
        self.volume_label.setText(row.volume)


class GestureAccuracyList(QWidget):
    """Liste des gestes, du moins fiable au plus fiable (les lignes sont réutilisées)."""

    def __init__(self, palette: Palette, thresholds: tuple[float, float]) -> None:
        super().__init__()
        self._palette = palette
        self._thresholds = thresholds
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(18)
        self._widgets: list[GestureRowWidget] = []
        self._rows: list[GestureRow] = []

    @property
    def rows(self) -> list[GestureRow]:
        """Lignes affichées, dans l'ordre."""
        return list(self._rows)

    def row_widget(self, gesture: str) -> GestureRowWidget:
        """Widget de la ligne d'un geste (KeyError s'il n'est pas affiché)."""
        for row, widget in zip(self._rows, self._widgets, strict=False):
            if row.gesture == gesture:
                return widget
        raise KeyError(gesture)

    def set_rows(self, rows: list[GestureRow]) -> None:
        """Remplace les lignes affichées."""
        while len(self._widgets) < len(rows):
            widget = GestureRowWidget(self._palette, self._thresholds)
            self._layout.addWidget(widget)
            self._widgets.append(widget)
        for i, widget in enumerate(self._widgets):
            if i < len(rows):
                widget.set_row(rows[i])
            widget.setVisible(i < len(rows))
        self._rows = list(rows)

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs des barres."""
        self._palette = palette
        for widget in self._widgets:
            widget.bar.apply_palette(palette)
