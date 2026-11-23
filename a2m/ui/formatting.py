"""Mise en forme des nombres à la française pour l'affichage (sans Qt)."""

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
