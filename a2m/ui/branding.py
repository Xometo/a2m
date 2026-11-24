"""Identité visuelle : logo du projet (barre latérale, icône de fenêtre et de barre des tâches)."""

import sys
from functools import cache
from importlib import resources
from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QIcon, QPixmap

APP_NAME = "A2M"
APP_USER_MODEL_ID = "a2m.banc-essai-emg"  # identifiant Windows de l'application
APP_DISPLAY_NAME = "A2M — Banc d'essai EMG"
ICON_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256)


@cache
def _logo_source() -> QPixmap:
    data = resources.files("a2m.ui").joinpath("assets/logo.png").read_bytes()
    pixmap = QPixmap()
    pixmap.loadFromData(data, "PNG")
    return pixmap


def logo_pixmap(size: int, device_pixel_ratio: float = 1.0) -> QPixmap:
    """Logo carré de `size` pixels logiques, net à la mise à l'échelle de l'écran."""
    physical = round(size * device_pixel_ratio)
    pixmap = _logo_source().scaled(
        physical,
        physical,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    pixmap.setDevicePixelRatio(device_pixel_ratio)
    return pixmap


def app_icon() -> QIcon:
    """Icône de l'application, déclinée en plusieurs tailles."""
    icon = QIcon()
    for size in ICON_SIZES:
        icon.addPixmap(logo_pixmap(size))
    return icon


def ico_path() -> Path | None:
    """Fichier .ico du logo (icône de la barre des tâches Windows), livré avec le paquet.

    Il n'est pas généré dans AppData : le Python du Microsoft Store y redirige les
    écritures vers un dossier privé que la barre des tâches ne voit pas.
    """
    path = Path(str(resources.files("a2m.ui").joinpath("assets/logo.ico")))
    return path if path.is_file() else None


def register_windows_app_id() -> None:
    """Sous Windows, fait afficher l'icône A2M (et non celle de Python) dans la barre des tâches."""
    if sys.platform != "win32":
        return
    import ctypes

    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_USER_MODEL_ID)
    except (AttributeError, OSError):
        pass  # sans conséquence : seule l'icône de la barre des tâches diffère
