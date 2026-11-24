"""Génération de la feuille QSS à partir d'une palette (sans dépendance Qt).

Les images utilisées par le QSS (flèche des listes déroulantes) sont des SVG
générés aux couleurs de la palette et écrits dans un dossier de cache : le
QSS ne peut référencer une image que par un chemin de fichier.
"""

import tempfile
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from string import Template

from a2m.ui.theme.palette import Palette

DEFAULT_ICON_DIR = Path(tempfile.gettempdir()) / "a2m_theme"

_CHEVRON_DOWN = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
    '<path d="M2.5 4.5 6 8l3.5-3.5" fill="none" stroke="{color}" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

_CHECK = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 16 16">'
    '<path d="M4 8.3 6.7 11 12 5.2" fill="none" stroke="{color}" stroke-width="2" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

# Jeton QSS → (modèle SVG, couleur de la palette utilisée).
ICONS: dict[str, tuple[str, Callable[[Palette], str]]] = {
    "icon_chevron_down": (_CHEVRON_DOWN, lambda p: p.text_muted),
    "icon_chevron_down_disabled": (_CHEVRON_DOWN, lambda p: p.text_faint),
    "icon_check": (_CHECK, lambda p: p.accent_text),
}


def load_template() -> str:
    """Lit le modèle `style.qss` livré avec le paquet."""
    return resources.files("a2m.ui.theme").joinpath("style.qss").read_text(encoding="utf-8")


def write_icons(palette: Palette, directory: Path = DEFAULT_ICON_DIR) -> dict[str, str]:
    """Écrit les icônes SVG de la palette ; renvoie `{jeton: chemin}` utilisable en QSS."""
    directory.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}
    for token, (svg, color_of) in ICONS.items():
        color = color_of(palette)
        path = directory / f"{token}_{color.lstrip('#').lower()}.svg"
        content = svg.format(color=color)
        if not path.exists() or path.read_text(encoding="utf-8") != content:
            path.write_text(content, encoding="utf-8")
        paths[token] = path.as_posix()  # le QSS attend des barres obliques
    return paths


def render_qss(
    palette: Palette, template: str | None = None, icon_dir: Path = DEFAULT_ICON_DIR
) -> str:
    """Remplace les `$jetons` du modèle par les couleurs et icônes de la palette.

    Raises
    ------
    KeyError
        Si le modèle utilise un jeton inconnu.
    """
    source = template if template is not None else load_template()
    return Template(source).substitute({**palette.qss_tokens(), **write_icons(palette, icon_dir)})
