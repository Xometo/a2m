"""Intégration de la fenêtre à Windows : barre de titre et icône de la barre des tâches.

Barre de titre (Windows 11) :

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


# ----------------------------------------------------------------------
# Icône de la barre des tâches
# ----------------------------------------------------------------------
# Le Python du Microsoft Store est une application « empaquetée » : Windows
# affiche alors l'icône du paquet (Python) et ignore l'identité déclarée pour le
# processus (SetCurrentProcessExplicitAppUserModelID). Poser l'identité sur la
# fenêtre elle-même (propriété System.AppUserModel.ID) fait afficher son icône.

_PKEY_FMTID = "9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3"  # propriétés System.AppUserModel.*
_PID_RELAUNCH_COMMAND = 2
_PID_RELAUNCH_ICON = 3
_PID_RELAUNCH_NAME = 4
_PID_ID = 5
_IID_IPROPERTYSTORE = "886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99"
_VT_LPWSTR = 31


def set_taskbar_identity(
    window: QWidget,
    app_id: str,
    icon_path: str | None = None,
    display_name: str | None = None,
    relaunch_command: str | None = None,
) -> bool:
    """Donne à la fenêtre son identité d'application Windows ; renvoie True si appliqué.

    Avec `icon_path` (fichier .ico), Windows lit l'icône du bouton de la barre des
    tâches dans ce fichier : sans elle, il la redemande à la fenêtre et ne l'obtient
    pas toujours (bouton vide ou miniature générique). Windows exige alors aussi
    le nom et la commande de relance.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    import uuid
    from ctypes import HRESULT, POINTER, byref, c_void_p, wintypes

    class GUID(ctypes.Structure):
        _fields_ = [
            ("data1", wintypes.DWORD),
            ("data2", wintypes.WORD),
            ("data3", wintypes.WORD),
            ("data4", ctypes.c_ubyte * 8),
        ]

        @classmethod
        def parse(cls, text: str) -> "GUID":
            u = uuid.UUID(text)
            return cls(u.fields[0], u.fields[1], u.fields[2], (ctypes.c_ubyte * 8)(*u.bytes[8:]))

    class PROPERTYKEY(ctypes.Structure):
        _fields_ = [("fmtid", GUID), ("pid", wintypes.DWORD)]

    class PROPVARIANT(ctypes.Structure):
        _fields_ = [
            ("vt", wintypes.USHORT),
            ("reserved1", wintypes.WORD),
            ("reserved2", wintypes.WORD),
            ("reserved3", wintypes.WORD),
            ("value", ctypes.c_wchar_p),
            ("padding", c_void_p),
        ]

    try:
        ctypes.windll.ole32.CoInitialize(None)
        store = c_void_p()
        hr = ctypes.windll.shell32.SHGetPropertyStoreForWindow(
            wintypes.HWND(int(window.winId())),
            byref(GUID.parse(_IID_IPROPERTYSTORE)),
            byref(store),
        )
        if hr != 0 or not store:
            return False
        vtable = ctypes.cast(ctypes.cast(store, POINTER(c_void_p))[0], POINTER(c_void_p))
        release = ctypes.WINFUNCTYPE(wintypes.ULONG, c_void_p)(vtable[2])
        set_value = ctypes.WINFUNCTYPE(
            HRESULT, c_void_p, POINTER(PROPERTYKEY), POINTER(PROPVARIANT)
        )(vtable[6])
        commit = ctypes.WINFUNCTYPE(HRESULT, c_void_p)(vtable[7])
        properties = [(_PID_ID, app_id)]
        if icon_path and display_name and relaunch_command:
            properties = [
                (_PID_RELAUNCH_COMMAND, relaunch_command),
                (_PID_RELAUNCH_NAME, display_name),
                (_PID_RELAUNCH_ICON, icon_path),
                *properties,
            ]
        try:
            for pid, text in properties:
                key = PROPERTYKEY(GUID.parse(_PKEY_FMTID), pid)
                value = PROPVARIANT()
                value.vt = _VT_LPWSTR
                value.value = text
                if set_value(store, byref(key), byref(value)) != 0:
                    return False
            if commit(store) != 0:
                return False
        finally:
            release(store)
    except (AttributeError, OSError):
        return False  # sans conséquence : seule l'icône de la barre des tâches diffère
    return True
