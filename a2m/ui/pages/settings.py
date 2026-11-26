"""Page « Paramètres » : réglages de `Config`, enregistrés dans settings.json."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.settings_store import (
    FIELDS,
    GROUPS,
    SETTINGS_PATH,
    FieldSpec,
    Value,
    changed_values,
    field_value,
    is_valid_address,
    load_config,
    normalize_address,
    save_config,
    validate,
)
from a2m.core.sources.muscle_bit import search_devices
from a2m.ui.formatting import fmt_float
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.fields import setup_spin_box
from a2m.ui.widgets.status_pill import StatusPill

EDITOR_WIDTH = 130
TEXT_EDITOR_WIDTH = 210  # adresse « BTH98:D3:11:FE:39:8F » en entier
ZERO_WIDTH_SPACE = "\u200b"  # point de coupure invisible dans les chemins
MUSCLE_BIT_GROUP = "MuscleBIT"

Device = tuple[str, str]  # (adresse, description)


class DeviceSearchWorker(QThread):
    """Recherche Bluetooth des appareils PLUX hors du thread principal (~10 s)."""

    found = pyqtSignal(object)  # list[Device]
    failed = pyqtSignal(str)

    def __init__(self, search: Callable[[Path], list[Device]], plux_dir: Path) -> None:
        super().__init__()
        self._search = search
        self._plux_dir = plux_dir

    def run(self) -> None:
        """Lance la recherche ; toute erreur passe par `failed`."""
        try:
            devices = self._search(self._plux_dir)
        except Exception as exc:  # message du pilote affiché tel quel
            self.failed.emit(str(exc))
            return
        self.found.emit(devices)


class SettingsPage(Page):
    """Édition des réglages ; ils s'appliquent au prochain démarrage de l'application.

    Toutes les pages reçoivent la configuration à leur création : la relancer
    est plus sûr que de modifier à chaud un filtre ou un protocole en cours.
    """

    restart_requested = pyqtSignal()

    def __init__(
        self,
        config: Config,
        palette: Palette,
        settings_path: Path = SETTINGS_PATH,
        load_warnings: list[str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Paramètres", "Réglages appliqués au prochain démarrage", parent)
        self._running = config  # configuration en cours d'utilisation
        self._path = Path(settings_path)
        self._saved, _ = load_config(self._path, base=self._defaults_for(config))
        self._edit = self._saved
        self._editors: dict[str, QWidget] = {}
        self._updating = False
        # Recherche du hub : fonction remplaçable dans les tests (pas de Bluetooth).
        self.search_devices: Callable[[Path], list[Device]] = search_devices
        self._search_worker: DeviceSearchWorker | None = None

        self._build_actions()
        self._build_body(load_warnings or [])
        self._show(self._edit)

    @staticmethod
    def _defaults_for(config: Config) -> Config:
        """Valeurs par défaut, avec les réglages non modifiables de la configuration courante."""
        return replace(Config(), fs=config.fs, n_channels=config.n_channels)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_actions(self) -> None:
        self._status = StatusPill()
        self.actions.addWidget(self._status)
        self._defaults_btn = QPushButton("Valeurs par défaut")
        self._defaults_btn.clicked.connect(self.reset_defaults)
        self.actions.addWidget(self._defaults_btn)
        self._revert_btn = QPushButton("Annuler les modifications")
        self._revert_btn.clicked.connect(self.revert)
        self.actions.addWidget(self._revert_btn)
        self._save_btn = QPushButton("Enregistrer")
        self._save_btn.setObjectName("Primary")
        self._save_btn.clicked.connect(self.save)
        self.actions.addWidget(self._save_btn)

    def _build_body(self, load_warnings: list[str]) -> None:
        self._banner = Card()
        self._banner_title = QLabel()
        self._banner_title.setObjectName("CardTitle")
        self._banner_text = QLabel()
        self._banner_text.setWordWrap(True)
        self._banner_text.setObjectName("Muted")
        row = QHBoxLayout()
        texts = QVBoxLayout()
        texts.addWidget(self._banner_title)
        texts.addWidget(self._banner_text)
        row.addLayout(texts, stretch=1)
        self._restart_btn = QPushButton("Redémarrer maintenant")
        self._restart_btn.setObjectName("Primary")
        self._restart_btn.clicked.connect(self.restart_requested)
        row.addWidget(self._restart_btn, alignment=Qt.AlignmentFlag.AlignVCenter)
        self._banner.body.addLayout(row)
        self.content.addWidget(self._banner)
        self._load_warnings = load_warnings

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        grid = QGridLayout(inner)
        grid.setContentsMargins(0, 0, 4, 0)
        grid.setSpacing(16)
        cards = [self._build_acquisition_card()]
        cards += [self._build_group_card(group) for group in GROUPS]
        cards.append(self._build_files_card())
        # Deux colonnes de même largeur, quel que soit le contenu des cartes.
        grid.setColumnMinimumWidth(0, 0)
        grid.setColumnMinimumWidth(1, 0)
        columns = [QVBoxLayout(), QVBoxLayout()]
        heights = [0, 0]
        for card in cards:  # répartit les cartes sur la colonne la moins remplie
            col = 0 if heights[0] <= heights[1] else 1
            columns[col].addWidget(card)
            heights[col] += card.sizeHint().height()
        for col, layout in enumerate(columns):
            layout.setSpacing(16)
            layout.addStretch()
            grid.addLayout(layout, 0, col)
            grid.setColumnStretch(col, 1)
        scroll.setWidget(inner)
        self.content.addWidget(scroll, stretch=1)

    def _row(self, card: Card, label: str, help_text: str, editor: QWidget) -> None:
        row = QHBoxLayout()
        row.setSpacing(16)
        texts = QVBoxLayout()
        texts.setSpacing(1)
        texts.addWidget(QLabel(label))
        if help_text:
            hint = QLabel(help_text)
            hint.setObjectName("Muted")
            hint.setWordWrap(True)
            texts.addWidget(hint)
        row.addLayout(texts, stretch=1)
        row.addWidget(editor, alignment=Qt.AlignmentFlag.AlignVCenter)
        card.body.addLayout(row)

    def _editor(self, spec: FieldSpec) -> QWidget:
        if spec.kind == "address":
            line = QLineEdit()
            line.setPlaceholderText(spec.placeholder)
            line.setFixedWidth(TEXT_EDITOR_WIDTH)
            line.setClearButtonEnabled(True)
            line.textChanged.connect(lambda v, n=spec.name: self._on_edited(n, v))
            return line
        if spec.kind == "bool":
            check = QCheckBox()
            check.setCursor(Qt.CursorShape.PointingHandCursor)
            check.toggled.connect(lambda v, n=spec.name: self._on_edited(n, v))
            return check
        if spec.kind == "int":
            spin: QSpinBox | QDoubleSpinBox = QSpinBox()
            spin.setRange(int(spec.minimum), int(spec.maximum))
            spin.setSingleStep(int(spec.step))
        else:
            spin = QDoubleSpinBox()
            spin.setRange(spec.minimum, spec.maximum)
            spin.setSingleStep(spec.step)
            spin.setDecimals(spec.decimals)
        setup_spin_box(spin)
        if spec.unit:
            spin.setSuffix(f" {spec.unit}")
        spin.setFixedWidth(EDITOR_WIDTH)
        spin.valueChanged.connect(lambda v, n=spec.name: self._on_edited(n, v))
        return spin

    def _build_group_card(self, group: str) -> Card:
        card = Card(group)
        for spec in (f for f in FIELDS if f.group == group):
            editor = self._editor(spec)
            self._editors[spec.name] = editor
            self._row(card, spec.label, spec.help, editor)
        if group == MUSCLE_BIT_GROUP:
            self._build_search_row(card)
        return card

    # ------------------------------------------------------------------
    # Recherche du hub MuscleBIT
    # ------------------------------------------------------------------

    def _build_search_row(self, card: Card) -> None:
        self._search_btn = QPushButton("Rechercher")
        self._search_btn.clicked.connect(self.start_search)
        self._row(
            card,
            "Rechercher le hub",
            "Si l'adresse a changé (autre hub, autre dongle) : trouve le hub et enregistre "
            "son adresse (environ 10 s). Hub allumé, OpenSignals fermé, acquisition arrêtée.",
            self._search_btn,
        )
        self._search_status = QLabel()
        self._search_status.setObjectName("Muted")
        self._search_status.setWordWrap(True)
        self._search_status.setVisible(False)
        card.body.addWidget(self._search_status)

    @property
    def is_searching(self) -> bool:
        """Une recherche Bluetooth est en cours."""
        return self._search_worker is not None and self._search_worker.isRunning()

    def _set_search_status(self, text: str) -> None:
        self._search_status.setText(text)
        self._search_status.setVisible(bool(text))

    def start_search(self) -> bool:
        """Lance la recherche du hub en arrière-plan ; False si une recherche est en cours."""
        if self.is_searching:
            return False
        self._search_btn.setEnabled(False)
        self._search_btn.setText("Recherche…")
        self._set_search_status("Recherche des appareils Bluetooth PLUX (environ 10 s)…")
        worker = DeviceSearchWorker(self.search_devices, Path(self._running.plux_dir))
        worker.found.connect(self._on_devices_found)
        worker.failed.connect(self._on_search_failed)
        worker.finished.connect(self._on_search_finished)
        self._search_worker = worker
        worker.start()
        return True

    def _on_search_finished(self) -> None:
        self._search_worker = None
        self._search_btn.setEnabled(True)
        self._search_btn.setText("Rechercher")

    def _on_search_failed(self, message: str) -> None:
        self._set_search_status(f"Recherche impossible : {message}")

    def _on_devices_found(self, devices: list[Device]) -> None:
        candidates = [(normalize_address(a), d) for a, d in devices]
        candidates = [(a, d) for a, d in candidates if is_valid_address(a) and a]
        if not candidates:
            self._set_search_status(
                "Aucun hub trouvé. Vérifiez qu'il est allumé (voyant), que le dongle "
                "Bluetooth est branché, qu'OpenSignals est fermé et qu'aucune acquisition "
                "n'est en cours, puis relancez la recherche."
            )
            return
        address = candidates[0][0] if len(candidates) == 1 else self.choose_device(candidates)
        if address is None:
            self._set_search_status("Recherche annulée : adresse inchangée.")
            return
        self.apply_found_address(address)

    def choose_device(self, devices: list[Device]) -> str | None:
        """Plusieurs appareils trouvés : l'utilisateur choisit (None s'il annule)."""
        items = [f"{a}  ·  {d}" for a, d in devices]
        choice, ok = QInputDialog.getItem(
            self, "Plusieurs appareils trouvés", "Appareil à utiliser :", items, 0, False
        )
        return devices[items.index(choice)][0] if ok and choice in items else None

    def apply_found_address(self, address: str) -> bool:
        """Enregistre l'adresse trouvée tout de suite, sans toucher aux autres modifications.

        L'adresse n'est lue qu'à la connexion : elle s'applique dès la prochaine
        acquisition, sans redémarrer l'application.
        """
        if address == self._saved.muscle_bit_address:
            self._set_search_status(f"Hub trouvé : {address}, adresse déjà enregistrée.")
            return True
        saved = replace(self._saved, muscle_bit_address=address)
        try:
            save_config(saved, self._path)
        except (OSError, ValueError) as exc:
            self._set_search_status(
                f"Hub trouvé ({address}) mais enregistrement impossible : {exc}"
            )
            return False
        previous = self._saved.muscle_bit_address
        self._saved = saved
        self._edit = replace(self._edit, muscle_bit_address=address)
        self._running.muscle_bit_address = address  # lue à la prochaine connexion
        self._updating = True
        try:
            self._set_editor(self._editors["muscle_bit_address"], address)
        finally:
            self._updating = False
        self._update_state()
        before = f" (ancienne : {previous})" if previous else ""
        self._set_search_status(
            f"Nouvelle adresse enregistrée : {address}{before}. "
            "Utilisée dès la prochaine connexion."
        )
        return True

    def shutdown(self) -> None:
        """Attend la fin d'une recherche en cours (avant fermeture)."""
        if self._search_worker is not None:
            self._search_worker.wait()

    def _readonly(self, card: Card, label: str, value: str, help_text: str = "") -> None:
        text = QLabel(value)
        text.setObjectName("Mono")
        text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._row(card, label, help_text, text)

    def _build_acquisition_card(self) -> Card:
        cfg = self._running
        card = Card("Acquisition")
        self._readonly(
            card,
            "Fréquence d'échantillonnage",
            f"{fmt_float(cfg.fs, 0)} Hz",
            "Imposée par le matériel.",
        )
        self._readonly(card, "Voies EMG", f"{cfg.n_channels} ({', '.join(cfg.channel_names)})")
        return card

    def _path_row(self, card: Card, label: str, path: Path, help_text: str = "") -> None:
        """Chemin sous son libellé, coupé si besoin : un long chemin n'élargit pas la carte."""
        block = QVBoxLayout()
        block.setSpacing(1)
        block.addWidget(QLabel(label))
        # Point de coupure invisible après chaque séparateur : le chemin peut passer à la ligne.
        text = str(path)
        for separator in ("\\", "/"):
            text = text.replace(separator, separator + ZERO_WIDTH_SPACE)
        value = QLabel(text)
        value.setObjectName("Mono")
        value.setWordWrap(True)
        value.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        value.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        block.addWidget(value)
        if help_text:
            hint = QLabel(help_text)
            hint.setObjectName("Muted")
            block.addWidget(hint)
        card.body.addLayout(block)

    def _build_files_card(self) -> Card:
        cfg = self._running
        card = Card("Fichiers")
        self._path_row(card, "Sessions", cfg.sessions_dir)
        self._path_row(card, "Mapping des doigts", cfg.mapping_path)
        self._path_row(card, "Modèle de main 3D", cfg.hand_model_path)
        self._path_row(card, "Réglages", self._path, "Ne contient que les valeurs modifiées.")
        return card

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    @property
    def edited(self) -> Config:
        """Réglages en cours d'édition."""
        return self._edit

    @property
    def is_dirty(self) -> bool:
        """Vrai si des modifications ne sont pas enregistrées."""
        return changed_values(self._edit, self._saved) != {}

    @property
    def needs_restart(self) -> bool:
        """Vrai si les réglages enregistrés diffèrent de ceux en cours d'utilisation."""
        return changed_values(self._saved, self._running) != {}

    def set_value(self, name: str, value: Value) -> None:
        """Modifie un réglage comme le ferait l'utilisateur (met à jour l'éditeur)."""
        self._set_editor(self._editors[name], value)

    @staticmethod
    def _set_editor(editor: QWidget, value: Value) -> None:
        if isinstance(editor, QCheckBox):
            editor.setChecked(bool(value))
        elif isinstance(editor, QLineEdit):
            editor.setText(str(value))
        else:
            editor.setValue(value)  # type: ignore[attr-defined]

    def save(self) -> bool:
        """Enregistre les réglages ; renvoie False s'ils sont incohérents ou non écrits."""
        try:
            save_config(self._edit, self._path)
        except (OSError, ValueError) as exc:
            self._status.set_state("Erreur", "error")
            self._status.setToolTip(str(exc))
            return False
        self._saved = self._edit
        self._load_warnings = []
        self._update_state()
        return True

    def revert(self) -> None:
        """Abandonne les modifications non enregistrées."""
        self._show(self._saved)

    def reset_defaults(self) -> None:
        """Remet toutes les valeurs par défaut (à enregistrer ensuite)."""
        self._show(self._defaults_for(self._running))

    # ------------------------------------------------------------------
    # Affichage et état
    # ------------------------------------------------------------------

    def _show(self, cfg: Config) -> None:
        self._updating = True
        try:
            for spec in FIELDS:
                self._set_editor(self._editors[spec.name], field_value(cfg, spec.name))
        finally:
            self._updating = False
        self._edit = cfg
        self._update_state()

    def _on_edited(self, name: str, value: Value) -> None:
        if self._updating:
            return
        spec = next(f for f in FIELDS if f.name == name)
        coerced: Value
        if spec.kind == "address":
            coerced = normalize_address(str(value))  # format vérifié par validate()
        elif spec.kind == "int":
            coerced = int(value)
        elif spec.kind == "bool":
            coerced = bool(value)
        else:
            coerced = float(value)
        self._edit = replace(self._edit, **{name: coerced})
        self._update_state()

    def _update_state(self) -> None:
        errors = validate(self._edit)
        dirty = self.is_dirty
        self._save_btn.setEnabled(dirty and not errors)
        self._revert_btn.setEnabled(dirty)
        self._restart_btn.setVisible(False)
        self._status.setToolTip("")
        if errors:
            self._status.set_state("À corriger", "error")
            self._show_banner("Réglages incohérents", " ".join(errors))
        elif dirty:
            self._status.set_state("Modifications non enregistrées", "warn")
            self._hide_or_warn()
        elif self.needs_restart:
            self._status.set_state("Enregistré", "ok")
            self._show_banner(
                "Redémarrage nécessaire",
                "Les réglages sont enregistrés ; ils s'appliqueront au prochain démarrage.",
            )
            self._restart_btn.setVisible(True)
        else:
            self._status.set_state("Enregistré", "ok")
            self._hide_or_warn()

    def _hide_or_warn(self) -> None:
        if self._load_warnings:
            self._show_banner(
                f"{self._path.name} partiellement ignoré", " ".join(self._load_warnings)
            )
        else:
            self._banner.setVisible(False)

    def _show_banner(self, title: str, text: str) -> None:
        self._banner_title.setText(title)
        self._banner_text.setText(text)
        self._banner.setVisible(True)
