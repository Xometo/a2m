"""Réglages communs des champs de saisie."""

from PyQt6.QtWidgets import QAbstractSpinBox

SPIN_TEXT_MARGIN = 8  # aligné sur la marge du texte des listes déroulantes


def setup_spin_box(spin: QAbstractSpinBox) -> QAbstractSpinBox:
    """Champ numérique sans boutons (clavier, molette) au texte bien aligné.

    Le QSS ne s'applique pas à la zone de texte interne : la marge est posée ici.
    """
    spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
    spin.lineEdit().setTextMargins(SPIN_TEXT_MARGIN, 0, 0, 0)
    return spin
