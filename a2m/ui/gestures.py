"""Libellés affichés des gestes (les étiquettes du CSV restent en snake_case)."""

GESTURE_NAMES: dict[str, str] = {
    "repos": "Repos",
    "main_ouverte": "Main ouverte",
    "main_fermee": "Main fermée",
    "pince": "Pince",
    "pointer": "Pointer",
}

GESTURE_HINTS: dict[str, str] = {
    "repos": "Main et avant-bras détendus",
    "main_ouverte": "Doigts tendus et écartés",
    "main_fermee": "Poing fermé, sans forcer",
    "pince": "Pouce contre index, autres doigts détendus",
    "pointer": "Index tendu, autres doigts repliés",
}


def gesture_name(label: str) -> str:
    """Libellé lisible d'une étiquette de geste."""
    return GESTURE_NAMES.get(label, label.replace("_", " ").capitalize())


def gesture_hint(label: str) -> str:
    """Consigne courte pour réaliser le geste (vide si inconnue)."""
    return GESTURE_HINTS.get(label, "")
