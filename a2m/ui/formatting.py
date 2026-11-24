"""Mise en forme des nombres et dates à la française pour l'affichage (sans Qt)."""

from datetime import datetime

_NBSP = " "  # espace fine insécable, séparateur de milliers


def fmt_int(value: int) -> str:
    """Entier avec séparateur de milliers : 197040 → « 197 040 »."""
    return f"{value:,}".replace(",", _NBSP)


def fmt_float(value: float, decimals: int = 1) -> str:
    """Décimal avec virgule : 999.74 → « 999,7 »."""
    text = f"{value:,.{decimals}f}"
    return text.replace(",", _NBSP).replace(".", ",")


def fmt_hz(value: float | None, decimals: int = 1) -> str:
    """Fréquence en Hz, ou « — » si inconnue."""
    return "—" if value is None else f"{fmt_float(value, decimals)} Hz"


def fmt_duration(seconds: float) -> str:
    """Durée au format HH:MM:SS (tronquée à la seconde)."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


_MONTHS = ("janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.",
           "nov.", "déc.")  # fmt: skip


def fmt_date(value: datetime | None, with_time: bool = True) -> str:
    """Date à la française : « 24 nov. 2026, 09:11 », ou « — » si inconnue."""
    if value is None:
        return "—"
    text = f"{value.day} {_MONTHS[value.month - 1]} {value.year}"
    return f"{text}, {value:%H:%M}" if with_time else text


def fmt_day_time(value: datetime | None) -> str:
    """Date courte sur deux lignes (en-têtes de colonnes) : « 24 nov.\n09:11 »."""
    if value is None:
        return "—"
    return f"{value.day} {_MONTHS[value.month - 1]}\n{value:%H:%M}"


def fmt_seconds(seconds: float | None) -> str:
    """Durée courte : « 2 min 23 s », « 45 s », ou « — » si inconnue."""
    if seconds is None:
        return "—"
    total = max(0, round(seconds))
    minutes, secs = divmod(total, 60)
    return f"{minutes} min {secs:02d} s" if minutes else f"{secs} s"
