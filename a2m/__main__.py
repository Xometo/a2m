"""Point d'entrée de l'application A2M."""

import os
import sys

import pyqtgraph as pg
from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtWidgets import QApplication

from a2m.core.config import Config
from a2m.ui.main_window import MainWindow
from a2m.ui.qt_platform import default_qpa_platform, read_proc_version
from a2m.ui.theme.manager import ThemeManager, load_fonts


def main() -> None:
    """Lance l'application A2M."""
    platform = default_qpa_platform(os.environ, read_proc_version())
    if platform is not None:
        os.environ["QT_QPA_PLATFORM"] = platform
    pg.setConfigOptions(antialias=False, useOpenGL=False)
    # Contextes OpenGL partagés : sans cela, une 2e vue 3D (pyqtgraph.opengl)
    # réutilise des shaders compilés dans le contexte de la 1re et n'affiche rien.
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)
    app.setStyle("Fusion")  # rendu identique sous Windows, Linux et macOS
    load_fonts()
    config = Config()
    theme = ThemeManager(app, config.theme)
    win = MainWindow(config, theme)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
