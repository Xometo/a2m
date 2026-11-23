"""Point d'entrée de l'application A2M."""

import sys

import pyqtgraph as pg
from PyQt6.QtWidgets import QApplication

from a2m.ui.main_window import MainWindow


def main() -> None:
    """Lance l'application A2M."""
    pg.setConfigOptions(antialias=False, useOpenGL=False)
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


main()
