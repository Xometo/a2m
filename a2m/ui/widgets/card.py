"""Cartes : conteneur à bords arrondis et carte d'indicateur."""

from PyQt6.QtWidgets import QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from a2m.ui.widgets.info_tip import InfoTip


class Card(QFrame):
    """Conteneur avec titre optionnel ; le contenu s'ajoute dans `body`."""

    def __init__(
        self,
        title: str | None = None,
        parent: QWidget | None = None,
        object_name: str = "Card",
    ) -> None:
        super().__init__(parent)
        self.setObjectName(object_name)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(12)

        self.header = QHBoxLayout()
        self.header.setSpacing(12)
        self.title_label: QLabel | None = None
        if title:
            self.title_label = QLabel(title)
            self.title_label.setObjectName("CardTitle")
            self.header.addWidget(self.title_label)
            self.header.addStretch()
            outer.addLayout(self.header)

        self.body = QVBoxLayout()
        self.body.setSpacing(10)
        outer.addLayout(self.body)

    def add_info(self, title: str, text: str) -> InfoTip:
        """Ajoute un « i » explicatif juste après le titre."""
        tip = InfoTip(title, text)
        self.header.insertWidget(1, tip)
        return tip


class StatCard(Card):
    """Carte d'indicateur : libellé, valeur en grand, ligne secondaire."""

    def __init__(self, label: str, value: str = "—", sub: str = "", parent: QWidget | None = None):
        super().__init__(parent=parent)
        self._label = QLabel(label)
        self._label.setObjectName("StatLabel")
        self._label_row = QHBoxLayout()
        self._label_row.setSpacing(6)
        self._label_row.addWidget(self._label)
        self._label_row.addStretch()
        self._value = QLabel(value)
        self._value.setObjectName("StatValue")
        self._sub = QLabel(sub)
        self._sub.setObjectName("StatSub")
        self._sub.setWordWrap(True)
        self.body.setSpacing(6)
        self.body.addLayout(self._label_row)
        self.body.addWidget(self._value)
        self.body.addWidget(self._sub)

    def add_info(self, title: str, text: str) -> InfoTip:  # type: ignore[override]
        """Ajoute un « i » explicatif juste après le libellé."""
        tip = InfoTip(title, text)
        self._label_row.insertWidget(1, tip)
        return tip

    def set_value(self, value: str, sub: str | None = None) -> None:
        """Met à jour la valeur (et la ligne secondaire si fournie)."""
        self._value.setText(value)
        if sub is not None:
            self._sub.setText(sub)

    def value_text(self) -> str:
        """Texte actuellement affiché comme valeur."""
        return self._value.text()
