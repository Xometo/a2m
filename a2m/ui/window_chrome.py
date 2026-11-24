"""Barre de titre de la fenêtre aux couleurs de l'application (Windows 11).

Qt laisse Windows dessiner la barre de titre. Sans réglage, elle suit le mode
sombre du système et apparaît noire au-dessus d'une interface claire. On
demande donc à DWM (le gestionnaire de fenêtres de Windows) une barre claire,
colorée comme le fond de l'application. Sans effet hors de Windows ; sous
Windows 10, seule la barre claire est appliquée (pas de couleur sur mesure).
"""

import sys

from PyQt6.QtWidgets import QWidget

from a2m.ui.theme.palette import Palette

# Attributs DWM (dwmapi.h).
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_BORDER_COLOR = 34  # Windows 11
DWMWA_CAPTION_COLOR = 35  # Windows 11
DWMWA_TEXT_COLOR = 36  # Windows 11


def colorref(hex_color: str) -> int:
    """Convertit `#RRGGBB` en COLORREF Windows (0x00BBGGRR)."""
    value = hex_color.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Couleur #RRGGBB attendue : {hex_color!r}")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return r | (g << 8) | (b << 16)


def apply_title_bar_colors(window: QWidget, palette: Palette) -> bool:
    """Barre de titre claire, couleur du fond de l'application ; renvoie True si appliqué."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    try:
        set_attribute = ctypes.windll.dwmapi.DwmSetWindowAttribute
    except (AttributeError, OSError):
        return False
    set_attribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    hwnd = wintypes.HWND(int(window.winId()))

    def set_dword(attribute: int, value: int) -> bool:
        data = wintypes.DWORD(value)
        return set_attribute(hwnd, attribute, ctypes.byref(data), ctypes.sizeof(data)) == 0

    applied = set_dword(DWMWA_USE_IMMERSIVE_DARK_MODE, 0)
    # Couleurs sur mesure : Windows 11 uniquement (refusées sans erreur ailleurs).
    set_dword(DWMWA_CAPTION_COLOR, colorref(palette.bg))
    set_dword(DWMWA_TEXT_COLOR, colorref(palette.text))
    set_dword(DWMWA_BORDER_COLOR, colorref(palette.border))
    return applied
