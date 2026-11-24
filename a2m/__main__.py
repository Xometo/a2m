"""Point d'entrée de l'application A2M."""

import os
import sys

import pyqtgraph as pg
from PyQt6.QtCore import QCoreApplication, Qt
from PyQt6.QtWidgets import QApplication

from a2m.core.settings_store import SETTINGS_PATH, load_config
from a2m.ui.branding import APP_NAME, app_icon, register_windows_app_id
from a2m.ui.main_window import MainWindow
from a2m.ui.qt_platform import default_qpa_platform, read_proc_version
from a2m.ui.theme.manager import apply_theme


def main() -> None:
    """Lance l'application A2M."""
    platform = default_qpa_platform(os.environ, read_proc_version())
    if platform is not None:
        os.environ["QT_QPA_PLATFORM"] = platform
    pg.setConfigOptions(antialias=False, useOpenGL=False)
    # Contextes OpenGL partagés : sans cela, une 2e vue 3D (pyqtgraph.opengl)
    # réutilise des shaders compilés dans le contexte de la 1re et n'affiche rien.
    QCoreApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    register_windows_app_id()  # Python classique : icône A2M dans la barre des tâches
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(app_icon())
    app.setStyle("Fusion")  # rendu identique sous Windows, Linux et macOS
    # Thème clair unique : on ignore le mode sombre du système (barre de titre,
    # boîtes de dialogue).
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    config, warnings = load_config(SETTINGS_PATH)
    for warning in warnings:
        print(f"Réglages : {warning}", file=sys.stderr)
    palette = apply_theme(app)
    win = MainWindow(config, palette, SETTINGS_PATH, warnings)
    win.showMaximized()  # occupe tout l'écran (barre de titre et barre des tâches visibles)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
