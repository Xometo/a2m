"""Palette de couleurs de l'interface (thème clair unique, aux couleurs du logo A2M).

Les pages et la feuille QSS n'utilisent que les noms de champs de `Palette`,
jamais une couleur codée en dur. Ce module n'importe pas Qt, pour pouvoir
être testé seul.

Principes (règles de conception Apple, couleurs du logo) : fond crème très
clair, cartes blanches sans bordure ; bleu marine du logo pour les actions,
la sélection et le focus ; cuivre du logo pour ce qui montre une quantité
ou un avancement (progression, curseurs, compte à rebours) ; vert, orange
et rouge pour les seuls états.
"""

from collections.abc import Sequence
from dataclasses import asdict, dataclass

# Champs dessinés hors QSS (pyqtgraph, OpenGL) : pas de jeton $nom correspondant.
NON_QSS_FIELDS: tuple[str, ...] = ("name", "plot_bg", "hand", "channels")


@dataclass(frozen=True)
class Palette:
    """Jeu de couleurs (chaînes CSS : `#RRGGBB` ou `rgba(r, g, b, a)`)."""

    name: str
    bg: str  # fond de fenêtre
    sidebar: str  # barre latérale (matériau plus « lourd » que le fond)
    sidebar_hover: str
    sidebar_selected: str  # pastille de l'entrée active
    surface: str  # cartes, champs
    surface_alt: str  # lignes sélectionnées, zones secondaires dans une carte
    plot_bg: str  # fond des graphes pyqtgraph et de la vue 3D
    control: str  # fond des boutons secondaires, contrôles segmentés, rails
    control_hover: str
    control_pressed: str  # retour immédiat à l'appui
    border: str  # séparateurs discrets
    border_strong: str  # contour des champs de saisie
    text: str
    text_muted: str  # texte secondaire
    text_faint: str  # libellés discrets (contraste ≥ 4,5:1 sur bg, surface, sidebar)
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_soft: str  # sélection teintée (lignes de tableau)
    accent_muted: str  # accent atténué (case cochée désactivée)
    accent_text: str  # texte posé sur l'accent
    highlight: str  # cuivre : quantités et avancement (aplats, très grand texte)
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

    def gesture_color(self, label: str, gestures: Sequence[str], rest_label: str = "repos") -> str:
        """Couleur d'un geste dans une liste de gestes : gris discret pour le repos,
        couleurs des voies pour les autres, dans l'ordre de la liste."""
        if label == rest_label:
            return self.border_strong
        others = [g for g in gestures if g != rest_label]
        index = others.index(label) if label in others else len(others)
        return self.channel_color(index)


PALETTE = Palette(
    name="a2m",
    bg="#F5F4EF",
    sidebar="#ECEBE4",
    sidebar_hover="#E5E4DC",
    sidebar_selected="#DFDDD4",
    surface="#FFFFFF",
    surface_alt="#F5F4EF",
    plot_bg="#FFFFFF",
    control="#E9E8E1",
    control_hover="#E1E0D8",
    control_pressed="#D5D3CA",
    border="#E7E5DE",
    border_strong="#D3D1C7",
    text="#141B2D",
    text_muted="#3E4659",
    text_faint="#5D6375",
    accent="#0B1F47",  # bleu marine du logo
    accent_hover="#1A3266",
    accent_pressed="#06142F",
    accent_soft="#E2E6EF",
    accent_muted="#A3ACBF",
    accent_text="#FFFFFF",
    highlight="#B98963",  # cuivre du logo
    success="#1E7B34",
    success_soft="rgba(36, 138, 61, 30)",
    warning="#A84B00",
    warning_soft="rgba(255, 149, 0, 38)",
    danger="#D70015",
    danger_soft="rgba(215, 0, 21, 24)",
    hand="#7C879E",
    # Bleu, cuivre foncé, vert, prune : distinctes, lisibles sur blanc (le rouge
    # reste réservé aux erreurs).
    channels=("#1F4E9C", "#A8622B", "#2E7D5B", "#7A4E9C"),
)
