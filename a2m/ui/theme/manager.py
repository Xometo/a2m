"""Application du thème à l'application Qt et notification des pages."""

from importlib import resources

import pyqtgraph as pg
from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtGui import QFontDatabase
from PyQt6.QtWidgets import QApplication

from a2m.ui.theme.palette import DARK, LIGHT, Palette, get_palette
from a2m.ui.theme.qss import render_qss

THEME_PREFERENCES: tuple[str, ...] = ("system", "dark", "light")


def load_fonts() -> list[str]:
    """Charge les polices embarquées (Inter, JetBrains Mono).

    Returns
    -------
    Liste des familles chargées. Vide si les fichiers sont absents : Qt
    se rabat alors sur les polices du système listées dans le QSS.
    """
    families: set[str] = set()
    fonts_dir = resources.files("a2m.ui.theme").joinpath("fonts")
    if not fonts_dir.is_dir():
        return []
    for entry in fonts_dir.iterdir():
        if not entry.name.endswith(".ttf"):
            continue
        font_id = QFontDatabase.addApplicationFontFromData(entry.read_bytes())
        if font_id >= 0:
            families.update(QFontDatabase.applicationFontFamilies(font_id))
    return sorted(families)


class ThemeManager(QObject):
    """Applique la palette active (QSS + pyqtgraph) et signale chaque changement.

    La préférence vaut `system`, `dark` ou `light`. En mode `system`, le
    thème suit le réglage clair/sombre du système d'exploitation.
    """

    palette_changed = pyqtSignal(object)  # Palette

    def __init__(self, app: QApplication, preference: str = "system") -> None:
        super().__init__(app)
        self._app = app
        self._preference = "system"
        self._palette: Palette = DARK
        app.styleHints().colorSchemeChanged.connect(self._on_system_scheme_changed)
        self.set_preference(preference)

    @property
    def palette(self) -> Palette:
        """Palette actuellement appliquée."""
        return self._palette

    @property
    def preference(self) -> str:
        """Préférence de l'utilisateur : `system`, `dark` ou `light`."""
        return self._preference

    def set_preference(self, preference: str) -> None:
        """Change la préférence et applique la palette correspondante."""
        if preference not in THEME_PREFERENCES:
            raise ValueError(f"Préférence de thème inconnue : {preference!r}")
        self._preference = preference
        self._apply(self._resolve())

    def toggle(self) -> None:
        """Bascule explicitement entre sombre et clair (quitte le mode système)."""
        self.set_preference("light" if self._palette is DARK else "dark")

    def _resolve(self) -> Palette:
        if self._preference != "system":
            return get_palette(self._preference)
        scheme = self._app.styleHints().colorScheme()
        return LIGHT if scheme == Qt.ColorScheme.Light else DARK

    def _on_system_scheme_changed(self, _scheme: Qt.ColorScheme) -> None:
        if self._preference == "system":
            self._apply(self._resolve())

    def _apply(self, palette: Palette) -> None:
        self._palette = palette
        pg.setConfigOption("background", palette.plot_bg)
        pg.setConfigOption("foreground", palette.text_faint)
        self._app.setStyleSheet(render_qss(palette))
        self.palette_changed.emit(palette)
