"""Application du thème (feuille QSS et options pyqtgraph) à l'application Qt."""

import pyqtgraph as pg
from PyQt6.QtWidgets import QApplication

from a2m.ui.theme.palette import PALETTE, Palette
from a2m.ui.theme.qss import render_qss


def apply_theme(app: QApplication, palette: Palette = PALETTE) -> Palette:
    """Applique la palette à toute l'application et la renvoie.

    Les éléments dessinés hors QSS (graphes, main 3D, icônes) se colorent
    ensuite via `apply_palette()` de chaque page.
    """
    pg.setConfigOption("background", palette.plot_bg)
    pg.setConfigOption("foreground", palette.text_faint)
    qss = render_qss(palette)
    if app.styleSheet() != qss:  # réappliquer restyle tous les widgets existants : coûteux
        app.setStyleSheet(qss)
    return palette
