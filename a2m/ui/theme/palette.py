"""Palettes de couleurs des thèmes clair et sombre.

Les deux palettes partagent exactement les mêmes champs : les pages et la
feuille QSS n'utilisent que ces noms, jamais une couleur codée en dur.
Ce module n'importe pas Qt, pour pouvoir être testé seul.
"""

from dataclasses import asdict, dataclass

THEME_NAMES: tuple[str, ...] = ("dark", "light")

# Champs dessinés hors QSS (pyqtgraph, OpenGL) : pas de jeton $nom correspondant.
NON_QSS_FIELDS: tuple[str, ...] = ("name", "hand", "channels")


@dataclass(frozen=True)
class Palette:
    """Jeu de couleurs d'un thème (chaînes CSS : `#RRGGBB` ou `rgba(r, g, b, a)`)."""

    name: str
    bg: str  # fond de fenêtre
    sidebar: str  # fond de la barre latérale
    surface: str  # fond des cartes
    surface_alt: str  # survol, élément sélectionné
    plot_bg: str  # fond des graphes pyqtgraph
    border: str
    border_strong: str
    text: str
    text_muted: str  # texte secondaire
    text_faint: str  # libellés discrets (contraste ≥ 4,5:1 sur surface)
    accent: str
    accent_hover: str
    accent_text: str  # texte posé sur l'accent
    success: str
    success_soft: str
    warning: str
    warning_soft: str
    danger: str
    danger_soft: str
    hand: str  # main virtuelle 3D (couleur de base, ombrée par l'éclairage)
    channels: tuple[str, ...]  # une couleur par voie EMG

    def qss_tokens(self) -> dict[str, str]:
        """Renvoie les couleurs à substituer dans le modèle QSS (hors `NON_QSS_FIELDS`)."""
        tokens = asdict(self)
        for name in NON_QSS_FIELDS:
            tokens.pop(name)
        return tokens

    def channel_color(self, index: int) -> str:
        """Couleur de la voie `index` (cyclique si plus de voies que de couleurs)."""
        return self.channels[index % len(self.channels)]


DARK = Palette(
    name="dark",
    bg="#0E1014",
    sidebar="#12151B",
    surface="#171B22",
    surface_alt="#1E2530",
    plot_bg="#13161C",
    border="#252A33",
    border_strong="#2C3542",
    text="#E6E9EF",
    text_muted="#A4ACBA",
    text_faint="#8A93A3",
    accent="#3DD6C4",
    accent_hover="#6BE2D4",
    accent_text="#0B1512",
    success="#5BE49B",
    success_soft="rgba(91, 228, 155, 31)",
    warning="#FFB454",
    warning_soft="rgba(255, 180, 84, 36)",
    danger="#FF6B8A",
    danger_soft="rgba(255, 107, 138, 36)",
    hand="#C9D1DC",
    channels=("#5AB8FF", "#5BE49B", "#FFB454", "#FF6B8A"),
)

LIGHT = Palette(
    name="light",
    bg="#F4F6F9",
    sidebar="#FFFFFF",
    surface="#FFFFFF",
    surface_alt="#EDF0F4",
    plot_bg="#FFFFFF",
    border="#E1E5EB",
    border_strong="#CBD2DB",
    text="#161A20",
    text_muted="#4A5361",
    text_faint="#5F6876",
    accent="#0B7A70",
    accent_hover="#096A61",
    accent_text="#FFFFFF",
    success="#1A7F4B",
    success_soft="rgba(26, 127, 75, 26)",
    warning="#9A5B00",
    warning_soft="rgba(154, 91, 0, 26)",
    danger="#C4314B",
    danger_soft="rgba(196, 49, 75, 26)",
    hand="#8D99AC",
    channels=("#0F6CBD", "#107C41", "#B35C00", "#C4314B"),
)


def get_palette(name: str) -> Palette:
    """Renvoie la palette `dark` ou `light`.

    Raises
    ------
    ValueError
        Si le nom est inconnu.
    """
    if name == "dark":
        return DARK
    if name == "light":
        return LIGHT
    raise ValueError(f"Thème inconnu : {name!r} (attendu : {', '.join(THEME_NAMES)})")
