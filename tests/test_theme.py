"""Tests des palettes et de la génération QSS (sans Qt)."""

import re
from dataclasses import fields

import pytest

from a2m.ui.theme.palette import (
    DARK,
    LIGHT,
    NON_QSS_FIELDS,
    THEME_NAMES,
    Palette,
    get_palette,
)
from a2m.ui.theme.qss import load_template, render_qss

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


@pytest.mark.parametrize("palette", [DARK, LIGHT], ids=["dark", "light"])
def test_colors_are_valid_css(palette: Palette) -> None:
    for key, value in palette.qss_tokens().items():
        assert _HEX.match(value) or _RGBA.match(value), f"{key} = {value!r}"
    for value in palette.channels:
        assert _HEX.match(value)
    assert _HEX.match(palette.hand)


@pytest.mark.parametrize("palette", [DARK, LIGHT], ids=["dark", "light"])
def test_text_contrast(palette: Palette) -> None:
    """Les textes restent lisibles (WCAG AA, 4,5:1) sur les fonds principaux."""
    for fg in (palette.text, palette.text_muted, palette.text_faint):
        for bg in (palette.bg, palette.surface, palette.sidebar):
            assert _contrast(fg, bg) >= 4.5, f"{fg} sur {bg}"
    assert _contrast(palette.accent_text, palette.accent) >= 4.5


def test_palettes_have_same_channel_count() -> None:
    assert len(DARK.channels) == len(LIGHT.channels) >= 4


def test_get_palette() -> None:
    assert [get_palette(n) for n in THEME_NAMES] == [DARK, LIGHT]
    with pytest.raises(ValueError):
        get_palette("rose")


def test_channel_color_cycles() -> None:
    assert DARK.channel_color(len(DARK.channels)) == DARK.channels[0]


@pytest.mark.parametrize("palette", [DARK, LIGHT], ids=["dark", "light"])
def test_render_qss_replaces_every_token(palette: Palette) -> None:
    qss = render_qss(palette)
    assert "$" not in qss
    assert palette.accent in qss


def test_template_uses_only_known_tokens() -> None:
    """Chaque jeton du modèle correspond à un champ de Palette, et inversement."""
    used = set(re.findall(r"\$([a-z_]+)", load_template()))
    known = {f.name for f in fields(Palette)} - set(NON_QSS_FIELDS)
    assert used == known


def test_render_qss_unknown_token() -> None:
    with pytest.raises(KeyError):
        render_qss(DARK, template="QWidget { color: $inexistant; }")
