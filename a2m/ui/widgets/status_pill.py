"""Pastille d'état colorée (ok, warn, error, neutral)."""

from PyQt6.QtWidgets import QLabel, QSizePolicy, QWidget

PILL_KINDS: tuple[str, ...] = ("neutral", "ok", "warn", "error")


class StatusPill(QLabel):
    """Petite étiquette arrondie dont la couleur dépend de son type."""

    def __init__(self, text: str = "", kind: str = "neutral", parent: QWidget | None = None):
        super().__init__(text, parent)
        self.setObjectName("StatusPill")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set_state(text, kind)

    def set_state(self, text: str, kind: str) -> None:
        """Change le texte et le type, puis force la réapplication du style."""
        if kind not in PILL_KINDS:
            raise ValueError(f"Type de pastille inconnu : {kind!r}")
        self.setText(text)
        if self.property("kind") != kind:
            self.setProperty("kind", kind)
            self.style().unpolish(self)
            self.style().polish(self)
