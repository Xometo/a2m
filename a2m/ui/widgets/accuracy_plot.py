"""Courbe de précision LOSO par version de modèle (historique des entraînements)."""

from collections.abc import Sequence

import pyqtgraph as pg
from PyQt6.QtWidgets import QWidget

from a2m.core.ml import HistoryEntry
from a2m.ui.formatting import fmt_day_time
from a2m.ui.theme.palette import Palette


class AccuracyPlot(pg.PlotWidget):
    """Précision LOSO (%) de chaque version enregistrée, de la plus ancienne à la plus récente.

    Axe horizontal : numéro de version, avec la date en info-bulle des points.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent=parent)
        self.setMenuEnabled(False)
        self.setMouseEnabled(x=False, y=False)
        self.hideButtons()
        self.setMinimumHeight(160)
        item = self.getPlotItem()
        item.setYRange(0, 100, padding=0.06)  # graduation 100 visible
        item.setLabel("left", "%")
        item.showGrid(x=False, y=True, alpha=0.25)
        self._line = item.plot([], [])
        self._points = pg.ScatterPlotItem(
            size=9, hoverable=True, tip=lambda x, y, data: f"Version {x:.0f} · {data} · {y:.0f} %"
        )
        item.addItem(self._points)
        self._entries: list[HistoryEntry] = []

    @property
    def n_points(self) -> int:
        """Versions affichées (avec une précision connue)."""
        return len(self._entries)

    def set_history(self, entries: Sequence[HistoryEntry]) -> None:
        """Affiche les versions qui ont une précision LOSO."""
        self._entries = [e for e in entries if e.loso_accuracy is not None]
        xs = list(range(1, len(self._entries) + 1))
        ys = [100.0 * (e.loso_accuracy or 0.0) for e in self._entries]
        self._line.setData(xs, ys)
        self._points.setData(
            [
                {"pos": (x, y), "data": f"{fmt_day_time(e.date)} · {e.classifier.upper()}"}
                for x, y, e in zip(xs, ys, self._entries, strict=True)
            ]
        )
        self.getPlotItem().setXRange(0.5, max(len(xs), 1) + 0.5, padding=0)
        bottom = self.getPlotItem().getAxis("bottom")
        bottom.setTicks([[(x, str(x)) for x in xs]])

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs du graphe : fond, axes, courbe en cuivre (quantité)."""
        self.setBackground(palette.plot_bg)
        item = self.getPlotItem()
        for name in ("left", "bottom"):
            axis = item.getAxis(name)
            axis.setPen(pg.mkPen(palette.border_strong))
            axis.setTextPen(pg.mkPen(palette.text_faint))
        self._line.setPen(pg.mkPen(palette.highlight, width=2))
        self._points.setBrush(pg.mkBrush(palette.highlight))
        self._points.setPen(pg.mkPen(palette.surface, width=1.5))
