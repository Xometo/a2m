"""Tests de la palette et de la génération QSS (sans Qt)."""

import re
from dataclasses import fields
from pathlib import Path

import pytest

from a2m.ui.theme.palette import NON_QSS_FIELDS, PALETTE, Palette
from a2m.ui.theme.qss import ICONS, load_template, render_qss, write_icons

_HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")
_RGBA = re.compile(r"^rgba\(\d{1,3}, \d{1,3}, \d{1,3}, \d{1,3}\)$")


def _luminance(hex_color: str) -> float:
    """Luminance relative WCAG d'une couleur #RRGGBB."""
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast(a: str, b: str) -> float:
    la, lb = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_colors_are_valid_css() -> None:
    for key, value in PALETTE.qss_tokens().items():
        assert _HEX.match(value) or _RGBA.match(value), f"{key} = {value!r}"
    for value in PALETTE.channels:
        assert _HEX.match(value)
    assert _HEX.match(PALETTE.hand) and _HEX.match(PALETTE.plot_bg)


def test_text_contrast() -> None:
    """Les textes restent lisibles (WCAG AA, 4,5:1) sur les fonds principaux."""
    p = PALETTE
    for fg in (p.text, p.text_muted, p.text_faint):
        for bg in (p.bg, p.surface, p.sidebar, p.sidebar_selected, p.control):
            if fg == p.text_faint and bg in (p.sidebar_selected, p.control):
                continue  # libellés discrets : jamais posés sur un contrôle
            assert _contrast(fg, bg) >= 4.5, f"{fg} sur {bg}"
    assert _contrast(p.accent_text, p.accent) >= 4.5
    assert _contrast(p.accent_text, p.accent_pressed) >= 4.5
    for state in (p.success, p.warning, p.danger):
        assert _contrast(state, p.surface) >= 4.5, state
    # Cuivre : aplats et très grand texte seulement (seuil WCAG 3:1).
    assert _contrast(p.highlight, p.surface) >= 3.0


def test_channel_colors() -> None:
    assert len(PALETTE.channels) >= 4
    assert len(set(PALETTE.channels)) == len(PALETTE.channels)
    assert PALETTE.danger not in PALETTE.channels  # le rouge reste réservé aux erreurs
    assert PALETTE.channel_color(len(PALETTE.channels)) == PALETTE.channels[0]
    for color in PALETTE.channels:  # traits lisibles sur fond blanc (≥ 3:1)
        assert _contrast(color, PALETTE.plot_bg) >= 3.0, color


def test_render_qss_replaces_every_token() -> None:
    qss = render_qss(PALETTE)
    assert "$" not in qss
    assert PALETTE.accent in qss


def test_template_uses_only_known_tokens() -> None:
    """Chaque jeton du modèle correspond à un champ de Palette ou à une icône, et inversement."""
    used = set(re.findall(r"\$([a-z_]+)", load_template()))
    known = ({f.name for f in fields(Palette)} - set(NON_QSS_FIELDS)) | set(ICONS)
    assert used == known


def test_render_qss_unknown_token() -> None:
    with pytest.raises(KeyError):
        render_qss(PALETTE, template="QWidget { color: $inexistant; }")


def test_icons_follow_palette(tmp_path: Path) -> None:
    """Les icônes SVG sont écrites aux couleurs de la palette et référencées par le QSS."""
    paths = write_icons(PALETTE, tmp_path)
    assert set(paths) == set(ICONS)
    assert PALETTE.text_muted in Path(paths["icon_chevron_down"]).read_text(encoding="utf-8")
    assert PALETTE.accent_text in Path(paths["icon_check"]).read_text(encoding="utf-8")
    assert "\\" not in paths["icon_chevron_down"]  # chemins QSS en barres obliques
    qss = render_qss(PALETTE, icon_dir=tmp_path)
    assert all(path in qss for path in paths.values())


def test_colorref() -> None:
    """Couleur de barre de titre Windows : COLORREF = 0x00BBGGRR."""
    from a2m.ui.window_chrome import colorref

    assert colorref("#0B1F47") == 0x471F0B
    assert colorref(PALETTE.bg) == int(PALETTE.bg[5:7] + PALETTE.bg[3:5] + PALETTE.bg[1:3], 16)
    with pytest.raises(ValueError):
        colorref("rgba(1, 2, 3, 4)")


def test_gesture_colors() -> None:
    gestures = ["main_fermee", "main_ouverte", "pince", "pointer", "repos"]
    colors = [PALETTE.gesture_color(g, gestures) for g in gestures]
    assert len(set(colors)) == len(colors)  # chaque geste a sa couleur
    assert PALETTE.gesture_color("repos", gestures) == PALETTE.border_strong
    assert PALETTE.danger not in colors
