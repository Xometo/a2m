"""Indicateur d'activité (rayons dont l'opacité tourne, style Apple) et état de chargement."""

import math

from PyQt6.QtCore import QPointF, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from a2m.ui.theme.palette import Palette

SPOKES = 12
STEP_MS = 75  # un tour en 0,9 s


class Spinner(QWidget):
    """Indicateur d'activité indéterminé ; tourne tant qu'il est visible."""

    def __init__(self, palette: Palette, size: int = 28, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._color = QColor(palette.text_muted)
        self._step = 0
        self._timer = QTimer(self)
        self._timer.setInterval(STEP_MS)
        self._timer.timeout.connect(self._advance)

    @property
    def is_spinning(self) -> bool:
        """Vrai si l'animation tourne."""
        return self._timer.isActive()

    def apply_palette(self, palette: Palette) -> None:
        """Couleur des rayons."""
        self._color = QColor(palette.text_muted)
        self.update()

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Démarre l'animation à l'affichage."""
        super().showEvent(event)
        self._timer.start()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        """Arrête l'animation quand l'indicateur est masqué."""
        super().hideEvent(event)
        self._timer.stop()

    def _advance(self) -> None:
        self._step = (self._step + 1) % SPOKES
        self.update()

    def paintEvent(self, _event) -> None:  # type: ignore[override]
        """Dessine les rayons, le plus opaque en tête de rotation."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        side = min(self.width(), self.height())
        center = QPointF(self.width() / 2, self.height() / 2)
        outer, inner = side * 0.48, side * 0.26
        pen = QPen()
        pen.setWidthF(max(2.0, side * 0.09))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        for i in range(SPOKES):
            age = (self._step - i) % SPOKES  # 0 = rayon de tête
            color = QColor(self._color)
            color.setAlphaF(1.0 - 0.75 * age / (SPOKES - 1))
            pen.setColor(color)
            painter.setPen(pen)
            angle = 2 * math.pi * i / SPOKES - math.pi / 2
            direction = QPointF(math.cos(angle), math.sin(angle))
            painter.drawLine(center + direction * inner, center + direction * outer)
        painter.end()


class LoadingState(QWidget):
    """Indicateur d'activité et message centrés, pour une zone en cours de chargement."""

    def __init__(
        self, palette: Palette, message: str, detail: str = "", parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.addStretch()
        self.spinner = Spinner(palette)
        layout.addWidget(self.spinner, alignment=Qt.AlignmentFlag.AlignHCenter)
        layout.addSpacing(8)
        self.message = QLabel(message)
        self.message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.message)
        self.detail = QLabel(detail)
        self.detail.setObjectName("Muted")
        self.detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail.setVisible(bool(detail))
        layout.addWidget(self.detail)
        layout.addStretch()

    def apply_palette(self, palette: Palette) -> None:
        """Couleur de l'indicateur."""
        self.spinner.apply_palette(palette)
