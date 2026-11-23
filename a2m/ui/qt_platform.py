"""Choix du backend d'affichage Qt selon l'environnement."""

from collections.abc import Mapping
from pathlib import Path

# Sous WSLg, les fenêtres Qt en Wayland restent grises et figées : on préfère
# X11 (XWayland) et on ne garde Wayland qu'en repli si xcb ne se charge pas.
WSL_PLATFORM = "xcb;wayland"


def is_wsl(proc_version: str) -> bool:
    """Vrai si le contenu de /proc/version indique un noyau WSL."""
    return "microsoft" in proc_version.lower()


def default_qpa_platform(env: Mapping[str, str], proc_version: str) -> str | None:
    """Renvoie la valeur à donner à QT_QPA_PLATFORM, ou None pour laisser Qt choisir.

    Un choix explicite de l'utilisateur (variable déjà définie) est toujours respecté.
    """
    if env.get("QT_QPA_PLATFORM"):
        return None
    return WSL_PLATFORM if is_wsl(proc_version) else None


def read_proc_version() -> str:
    """Lit /proc/version (chaîne vide hors Linux)."""
    try:
        return Path("/proc/version").read_text(encoding="utf-8")
    except OSError:
        return ""
