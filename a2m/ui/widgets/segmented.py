"""Contrôle segmenté : boutons exclusifs côte à côte (ex. Brut / Filtré)."""

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QPushButton, QSizePolicy, QWidget


class Segmented(QFrame):
    """Groupe de boutons exclusifs ; émet `changed` avec la clé sélectionnée."""

    changed = pyqtSignal(str)

    def __init__(
        self, options: list[tuple[str, str]], current: str, parent: QWidget | None = None
    ) -> None:
        """
        Parameters
        ----------
        options:
            Paires (clé, libellé affiché).
        current:
            Clé sélectionnée au départ.
        """
        super().__init__(parent)
        self.setObjectName("Segmented")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(3, 3, 3, 3)
        layout.setSpacing(2)
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)
        self._buttons: dict[str, QPushButton] = {}
        for key, label in options:
            btn = QPushButton(label)
            btn.setObjectName("Segment")
            btn.setCheckable(True)
            btn.setChecked(key == current)
            btn.clicked.connect(lambda _checked, k=key: self.changed.emit(k))
            self._group.addButton(btn)
            self._buttons[key] = btn
            layout.addWidget(btn)

    def current(self) -> str:
        """Clé actuellement sélectionnée."""
        for key, btn in self._buttons.items():
            if btn.isChecked():
                return key
        return ""

    def set_current(self, key: str) -> None:
        """Sélectionne `key` par programme et émet `changed`."""
        self._buttons[key].setChecked(True)
        self.changed.emit(key)
