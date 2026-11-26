"""Page « Mapping doigts » : édition de la position des cinq doigts pour chaque geste."""

from PyQt6.QtCore import QModelIndex, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QStackedWidget,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.mapping import (
    FINGERS,
    GestureMapping,
    HandPose,
    gesture_list,
    load_mapping,
    make_label,
    save_mapping,
)
from a2m.ui.formatting import fmt_float
from a2m.ui.gestures import gesture_name
from a2m.ui.hand_asset import LoadedHand, load_hand_model
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.fields import setup_spin_box
from a2m.ui.widgets.hand_view import HandLoader, HandView
from a2m.ui.widgets.spinner import LoadingState
from a2m.ui.widgets.status_pill import StatusPill

FINGER_NAMES: dict[str, str] = {
    "pouce": "Pouce",
    "index": "Index",
    "majeur": "Majeur",
    "annulaire": "Annulaire",
    "auriculaire": "Auriculaire",
}
SLIDER_STEPS = 100  # résolution des curseurs (flexion 0..1 par pas de 0,01)


class _FlexionDelegate(QStyledItemDelegate):
    """Édition d'une cellule par un champ numérique borné à [0, 1]."""

    def createEditor(  # noqa: N802
        self, parent: QWidget, option: QStyleOptionViewItem, index: QModelIndex
    ) -> QWidget:
        spin = QDoubleSpinBox(parent)
        setup_spin_box(spin)
        spin.setRange(0.0, 1.0)
        spin.setSingleStep(0.05)
        spin.setDecimals(2)
        return spin

    def displayText(self, value: object, locale: object) -> str:  # noqa: N802
        try:
            return fmt_float(float(value), 2)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return str(value)


class MappingPage(Page):
    """Tableau gestes × doigts, curseurs du geste choisi et aperçu 3D.

    Le mapping édité reste en mémoire tant qu'il n'est pas enregistré ;
    `mapping_saved` est émis après chaque enregistrement réussi.
    """

    mapping_saved = pyqtSignal(object)  # GestureMapping

    def __init__(self, config: Config, palette: Palette, parent: QWidget | None = None) -> None:
        super().__init__("Mapping doigts", "Position des cinq doigts pour chaque geste", parent)
        self._cfg = config
        self._labels = list(dict.fromkeys([config.rest_label, *config.gestures]))
        self._mapping = GestureMapping().ensure(self._labels)
        self._saved = self._mapping.copy()
        self._current = self._labels[0]
        self._updating = False  # évite les boucles curseur ↔ tableau
        self._palette = palette
        # Vue 3D créée vide ici, avant l'affichage de la fenêtre (voir HandView) ;
        # le modèle est chargé en arrière-plan à la première ouverture de la page.
        self._hand = HandView(palette, deferred=True)
        self._loader: HandLoader | None = None

        self._build_actions()
        self._build_body(palette)
        self.reload()

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_actions(self) -> None:
        self._status = StatusPill()
        self.actions.addWidget(self._status)
        self._new_btn = QPushButton("Nouveau geste")
        self._new_btn.setToolTip(
            "Créer un geste, régler ses doigts, l'enregistrer : il apparaît ensuite "
            "dans le protocole de la page Enregistrement."
        )
        self._new_btn.clicked.connect(self.prompt_new_gesture)
        self.actions.addWidget(self._new_btn)
        self._delete_btn = QPushButton("Supprimer le geste")
        self._delete_btn.setObjectName("Danger")
        self._delete_btn.clicked.connect(self.confirm_remove_current)
        self.actions.addWidget(self._delete_btn)
        self._defaults_btn = QPushButton("Tout rétablir")
        self._defaults_btn.setToolTip("Valeurs par défaut pour tous les gestes")
        self._defaults_btn.clicked.connect(self.reset_all)
        self.actions.addWidget(self._defaults_btn)
        self._reload_btn = QPushButton("Recharger")
        self._reload_btn.clicked.connect(self.reload)
        self.actions.addWidget(self._reload_btn)
        self._save_btn = QPushButton("Enregistrer")
        self._save_btn.setObjectName("Primary")
        self._save_btn.clicked.connect(self.save)
        self.actions.addWidget(self._save_btn)

    def _build_body(self, palette: Palette) -> None:
        row = QHBoxLayout()
        row.setSpacing(16)

        left = QVBoxLayout()
        left.setSpacing(16)
        left.addWidget(self._build_table_card())
        left.addWidget(self._build_sliders_card())
        left.addStretch()
        left_widget = QWidget()
        left_widget.setLayout(left)
        left.setContentsMargins(0, 0, 0, 0)
        left_widget.setFixedWidth(560)
        row.addWidget(left_widget)

        # La main 3D est créée à la première ouverture de la page (voir showEvent) :
        # en attendant, un indicateur montre que l'aperçu se charge.
        hand_card = Card("Aperçu", object_name="PlotCard")
        self._hand_stack = QStackedWidget()
        self._hand_stack.setObjectName("InCard")  # fond de la carte, pas de la fenêtre
        self._loading = LoadingState(
            palette, "Chargement de la main 3D…", "Préparation du modèle, quelques secondes au plus"
        )
        self._hand_stack.addWidget(self._loading)
        self._hand_stack.addWidget(self._hand)
        hand_card.body.addWidget(self._hand_stack, stretch=1)
        self._recenter_btn = QPushButton("Recentrer")
        self._recenter_btn.setEnabled(False)
        hand_card.header.addWidget(self._recenter_btn)
        self._hand_hint = QLabel("Glisser pour tourner, molette pour zoomer.")
        self._hand_hint.setObjectName("Muted")
        self._hand_hint.setWordWrap(True)
        self._hand_hint.setVisible(False)
        hand_card.body.addWidget(self._hand_hint)
        row.addWidget(hand_card, stretch=1)

        self.content.addLayout(row, stretch=1)

    def _build_table_card(self) -> Card:
        card = Card("Gestes")
        table = QTableWidget(0, len(FINGERS))
        table.setHorizontalHeaderLabels([FINGER_NAMES[f] for f in FINGERS])
        table.setItemDelegate(_FlexionDelegate(table))
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked
            | QAbstractItemView.EditTrigger.EditKeyPressed
            | QAbstractItemView.EditTrigger.AnyKeyPressed
        )
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        table.verticalHeader().setDefaultSectionSize(34)
        table.setShowGrid(False)
        table.verticalHeader().setHighlightSections(False)
        table.horizontalHeader().setHighlightSections(False)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.itemChanged.connect(self._on_item_changed)
        table.currentCellChanged.connect(self._on_current_cell_changed)
        self._table = table
        self._rebuild_table()
        card.body.addWidget(table)
        hint = QLabel("0 = doigt tendu, 1 = doigt fléchi. Double-clic pour saisir une valeur.")
        hint.setObjectName("Muted")
        card.body.addWidget(hint)
        return card

    def _build_sliders_card(self) -> Card:
        card = Card("Doigts")
        assert card.title_label is not None
        self._sliders_title = card.title_label

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(10)
        self._sliders: dict[str, QSlider] = {}
        self._slider_values: dict[str, QLabel] = {}
        for r, finger in enumerate(FINGERS):
            grid.addWidget(QLabel(FINGER_NAMES[finger]), r, 0)
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(0, SLIDER_STEPS)
            slider.setCursor(Qt.CursorShape.PointingHandCursor)
            slider.valueChanged.connect(lambda v, f=finger: self._on_slider(f, v))
            grid.addWidget(slider, r, 1)
            value = QLabel()
            value.setObjectName("Mono")
            value.setFixedWidth(40)
            value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            grid.addWidget(value, r, 2)
            self._sliders[finger] = slider
            self._slider_values[finger] = value
        grid.setColumnStretch(1, 1)
        card.body.addLayout(grid)

        buttons = QHBoxLayout()
        for text, handler in (
            ("Tout tendre", lambda: self.set_current_pose(HandPose.uniform(0.0))),
            ("Tout fléchir", lambda: self.set_current_pose(HandPose.uniform(1.0))),
            ("Valeurs par défaut", self.reset_current),
        ):
            btn = QPushButton(text)
            btn.clicked.connect(handler)
            buttons.addWidget(btn)
        buttons.addStretch()
        card.body.addLayout(buttons)
        return card

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    @property
    def mapping(self) -> GestureMapping:
        """Copie du mapping en cours d'édition."""
        return self._mapping.copy()

    @property
    def is_dirty(self) -> bool:
        """Vrai si des modifications ne sont pas enregistrées."""
        return self._mapping != self._saved

    @property
    def current_gesture(self) -> str:
        """Geste sélectionné."""
        return self._current

    @property
    def hand_view(self) -> HandView | None:
        """Vue 3D de la main (None tant que le modèle se charge)."""
        return self._hand if self._hand.is_loaded else None

    def ensure_hand_loaded(self) -> HandView:
        """Charge la main 3D tout de suite si ce n'est pas déjà fait (chargement synchrone)."""
        if not self._hand.is_loaded:
            self._on_hand_loaded(load_hand_model(self._cfg.hand_model_path))
        return self._hand

    def showEvent(self, event) -> None:  # type: ignore[override]
        """À la première ouverture, charge la main 3D en arrière-plan."""
        super().showEvent(event)
        if not self._hand.is_loaded and self._loader is None:
            self._loader = HandLoader(self._cfg.hand_model_path, self)
            self._loader.loaded.connect(self._on_hand_loaded)
            self._loader.start()

    def shutdown(self) -> None:
        """Attend la fin d'un chargement en cours (à appeler avant de fermer la fenêtre)."""
        if self._loader is not None and self._loader.isRunning():
            self._loader.wait()

    def _on_hand_loaded(self, model: LoadedHand) -> None:
        """Construit la main (fil principal) et remplace l'indicateur de chargement."""
        if self._hand.is_loaded:
            return  # déjà chargée (chargement synchrone pendant que le fil tournait)
        self._hand.set_model(model)
        self._hand_stack.setCurrentWidget(self._hand)
        self._recenter_btn.clicked.connect(self._hand.reset_camera)
        self._recenter_btn.setEnabled(self._hand.is_3d_available)
        if not self._hand.uses_mesh_model:
            self._hand_hint.setText(f"Main simplifiée : {self._hand.fallback_reason}.")
        self._hand_hint.setVisible(True)
        self._hand.set_pose(self._mapping.pose_for(self._current))

    @property
    def labels(self) -> list[str]:
        """Gestes affichés : repos, gestes de la configuration, gestes créés."""
        return list(self._labels)

    def is_custom(self, label: str) -> bool:
        """Vrai pour un geste créé dans cette page (supprimable)."""
        return label != self._cfg.rest_label and label not in self._cfg.gestures

    def add_gesture(self, name: str) -> str:
        """Crée un geste (main ouverte au départ) et le sélectionne ; renvoie son étiquette.

        Lève ValueError si le nom est vide ou si le geste existe déjà, OSError
        si le fichier ne peut pas être écrit. La création est enregistrée tout de
        suite : le geste est aussitôt proposé dans la page Enregistrement. Les
        autres modifications en cours restent à enregistrer.
        """
        label = make_label(name)
        if label in self._labels:
            raise ValueError(f"Le geste « {gesture_name(label)} » existe déjà.")
        pose = HandPose.uniform(0.0)
        self._persist(lambda m: m.set_pose(label, pose))
        self._mapping.set_pose(label, pose)
        self._labels.append(label)
        self._rebuild_table()
        self._refresh_all()
        self.select_gesture(label)
        return label

    def prompt_new_gesture(self) -> None:
        """Demande le nom du nouveau geste."""
        name, ok = QInputDialog.getText(self, "Nouveau geste", "Nom du geste (ex. Pouce levé) :")
        if not ok:
            return
        try:
            self.add_gesture(name)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Nouveau geste", str(exc))

    def confirm_remove_current(self) -> None:
        """Demande confirmation, puis supprime le geste sélectionné."""
        label = self._current
        if not self.is_custom(label):
            return
        answer = QMessageBox.question(
            self,
            "Supprimer le geste",
            f"Supprimer « {gesture_name(label)} » ? Il ne sera plus proposé à "
            "l'enregistrement. Les sessions déjà enregistrées ne sont pas modifiées.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            try:
                self.remove_current()
            except OSError as exc:
                QMessageBox.warning(self, "Supprimer le geste", str(exc))

    def remove_current(self) -> bool:
        """Supprime le geste sélectionné s'il a été créé ici ; renvoie True si c'est fait.

        La suppression est enregistrée tout de suite (le geste disparaît de la
        page Enregistrement). Les sessions déjà enregistrées ne sont pas modifiées.
        """
        label = self._current
        if not self.is_custom(label):
            return False
        self._persist(lambda m: m.remove(label))
        self._mapping.remove(label)
        index = self._labels.index(label)
        self._labels.remove(label)
        self._current = self._labels[max(0, index - 1)]
        self._rebuild_table()
        self._refresh_all()
        self.select_gesture(self._current)
        return True

    def _persist(self, change) -> None:  # type: ignore[no-untyped-def]
        """Applique `change` au mapping enregistré et l'écrit, sans les autres modifications."""
        saved = self._saved.copy()
        change(saved)
        save_mapping(saved, self._cfg.mapping_path)
        self._saved = saved
        self.mapping_saved.emit(saved.copy())

    def _rebuild_table(self) -> None:
        """Une ligne par geste de `_labels`."""
        table = self._table
        self._updating = True
        try:
            table.setRowCount(len(self._labels))
            table.setVerticalHeaderLabels([gesture_name(label) for label in self._labels])
            for r in range(len(self._labels)):
                for c in range(len(FINGERS)):
                    if table.item(r, c) is None:
                        item = QTableWidgetItem()
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                        table.setItem(r, c, item)
        finally:
            self._updating = False
        header_h = table.horizontalHeader().sizeHint().height()
        table.setFixedHeight(header_h + 34 * len(self._labels) + 2 * table.frameWidth())

    def select_gesture(self, label: str) -> None:
        """Sélectionne un geste (tableau, curseurs et aperçu suivent)."""
        self._table.selectRow(self._labels.index(label))
        self._show_gesture(label)

    def set_current_pose(self, pose: HandPose) -> None:
        """Remplace la pose du geste sélectionné."""
        self._mapping.set_pose(self._current, pose)
        self._refresh_all()

    def reset_current(self) -> None:
        """Valeurs par défaut pour le geste sélectionné."""
        self._mapping.reset(self._current)
        self._refresh_all()

    def reset_all(self) -> None:
        """Valeurs par défaut pour tous les gestes (non enregistré)."""
        self._mapping = GestureMapping().ensure(self._labels)
        self._refresh_all()

    def reload(self) -> None:
        """Relit le fichier (abandonne les modifications non enregistrées)."""
        path = self._cfg.mapping_path
        builtin = list(dict.fromkeys([self._cfg.rest_label, *self._cfg.gestures]))
        error = None
        try:
            mapping = load_mapping(path, builtin)
        except (OSError, ValueError) as exc:
            mapping = GestureMapping().ensure(builtin)
            error = f"{path.name} invalide : {exc}"
        self._mapping = mapping
        self._labels = [self._cfg.rest_label, *gesture_list(self._cfg.gestures, mapping)]
        if self._current not in self._labels:
            self._current = self._labels[0]
        self._rebuild_table()
        self._saved = mapping.copy() if error is None else GestureMapping({})
        self._refresh_all()
        if error is not None:
            self._status.set_state("Fichier invalide", "error")
            self._status.setToolTip(f"{error}\nValeurs par défaut affichées.")
        elif not path.exists():
            self._status.setToolTip(f"{path} n'existe pas encore : valeurs par défaut.")
        self.select_gesture(self._current)

    def save(self) -> bool:
        """Enregistre le mapping ; renvoie False en cas d'erreur d'écriture."""
        try:
            save_mapping(self._mapping, self._cfg.mapping_path)
        except OSError as exc:
            self._status.set_state("Erreur d'écriture", "error")
            self._status.setToolTip(str(exc))
            return False
        self._saved = self._mapping.copy()
        self._update_status()
        self.mapping_saved.emit(self._mapping.copy())
        return True

    def apply_palette(self, palette: Palette) -> None:
        """Recolore la main 3D."""
        self._palette = palette
        self._loading.apply_palette(palette)
        self._hand.apply_palette(palette)

    # ------------------------------------------------------------------
    # Synchronisation tableau / curseurs / aperçu
    # ------------------------------------------------------------------

    def _show_gesture(self, label: str) -> None:
        self._current = label
        self._delete_btn.setEnabled(self.is_custom(label))
        self._sliders_title.setText(f"Doigts · {gesture_name(label)}")
        self._refresh_sliders()
        self._show_pose(self._mapping.pose_for(label))

    def _show_pose(self, pose: HandPose) -> None:
        self._hand.set_pose(pose)  # retenue, puis appliquée dès que le modèle est chargé

    def _refresh_all(self) -> None:
        self._updating = True
        try:
            for r, label in enumerate(self._labels):
                pose = self._mapping.pose_for(label)
                for c, value in enumerate(pose.flexion):
                    self._table.item(r, c).setData(Qt.ItemDataRole.EditRole, value)
        finally:
            self._updating = False
        self._show_gesture(self._current)
        self._update_status()

    def _refresh_sliders(self) -> None:
        self._updating = True
        try:
            pose = self._mapping.pose_for(self._current)
            for finger, value in zip(FINGERS, pose.flexion):
                self._sliders[finger].setValue(round(value * SLIDER_STEPS))
                self._slider_values[finger].setText(fmt_float(value, 2))
        finally:
            self._updating = False

    def _update_status(self) -> None:
        dirty = self.is_dirty
        self._save_btn.setEnabled(dirty)
        if dirty:
            self._status.set_state("Modifications non enregistrées", "warn")
        else:
            self._status.set_state("Enregistré", "ok")
        self._status.setToolTip(str(self._cfg.mapping_path))

    def _on_slider(self, finger: str, value: int) -> None:
        if self._updating:
            return
        flexion = value / SLIDER_STEPS
        pose = self._mapping.pose_for(self._current).with_finger(finger, flexion)
        self._mapping.set_pose(self._current, pose)
        self._slider_values[finger].setText(fmt_float(flexion, 2))
        self._updating = True
        try:
            r, c = self._labels.index(self._current), FINGERS.index(finger)
            self._table.item(r, c).setData(Qt.ItemDataRole.EditRole, flexion)
        finally:
            self._updating = False
        self._show_pose(pose)
        self._update_status()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._updating:
            return
        label = self._labels[item.row()]
        finger = FINGERS[item.column()]
        try:
            value = float(item.data(Qt.ItemDataRole.EditRole))
            pose = self._mapping.pose_for(label).with_finger(finger, value)
        except (TypeError, ValueError):
            self._refresh_all()  # valeur refusée : on réaffiche l'existant
            return
        self._mapping.set_pose(label, pose)
        if label != self._current:
            self.select_gesture(label)
        else:
            self._refresh_sliders()
            self._show_pose(pose)
        self._update_status()

    def _on_current_cell_changed(self, row: int, *_: int) -> None:
        if 0 <= row < len(self._labels) and self._labels[row] != self._current:
            self._show_gesture(self._labels[row])
