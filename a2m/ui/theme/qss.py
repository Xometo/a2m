"""Génération de la feuille QSS à partir d'une palette (sans dépendance Qt)."""

from importlib import resources
from string import Template

from a2m.ui.theme.palette import Palette


def load_template() -> str:
    """Lit le modèle `style.qss` livré avec le paquet."""
    return resources.files("a2m.ui.theme").joinpath("style.qss").read_text(encoding="utf-8")


def render_qss(palette: Palette, template: str | None = None) -> str:
    """Remplace les `$jetons` du modèle par les couleurs de la palette.

    Raises
    ------
    KeyError
        Si le modèle utilise un jeton absent de la palette.
    """
    source = template if template is not None else load_template()
    return Template(source).substitute(palette.qss_tokens())
