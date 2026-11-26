"""Page « Entraînement » : sessions, validation par session, modèle et historique."""

from pathlib import Path

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.coverage import compute_coverage
from a2m.core.ml import CLASSIFIERS, LosoResult, read_history, save_model
from a2m.core.sessions import SessionSummary, list_sessions
from a2m.ui import glossary
from a2m.ui.formatting import fmt_date, fmt_duration, fmt_int
from a2m.ui.gestures import gesture_name
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.training_worker import TrainingOutcome, TrainingWorker
from a2m.ui.widgets.accuracy_plot import AccuracyPlot
from a2m.ui.widgets.card import Card, StatCard
from a2m.ui.widgets.info_tip import InfoTip, tip_html
from a2m.ui.widgets.segmented import Segmented
from a2m.ui.widgets.status_pill import StatusPill
from a2m.ui.widgets.training_dialog import TrainingDialog

SIMULATED_SOURCES = ("Simulée",)  # décochées par défaut : signal sans rapport avec le geste
ROW_HEIGHT = 32
MAX_CONFUSION_ALPHA = 0.55  # opacité du cuivre pour une case à 100 %


def fmt_pct(value: float | None) -> str:
    """Pourcentage arrondi, « — » si inconnu."""
    return "—" if value is None else f"{100 * value:.0f} %"


def _table(columns: list[str]) -> QTableWidget:
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(columns)
    table.verticalHeader().setVisible(False)
    table.verticalHeader().setDefaultSectionSize(ROW_HEIGHT)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
    table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    table.setShowGrid(False)
    table.horizontalHeader().setHighlightSections(False)
    table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return table


def _fit_height(table: QTableWidget) -> None:
    """Hauteur ajustée au nombre de lignes : pas de défilement interne."""
    header = table.horizontalHeader().sizeHint().height() if table.horizontalHeader() else 0
    table.setFixedHeight(header + ROW_HEIGHT * table.rowCount() + 2 * table.frameWidth())


def _item(text: str, center: bool = True) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    if center:
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
    return item


class HeatDelegate(QStyledItemDelegate):
    """Peint le fond de la case (rôle BackgroundRole) avant le contenu.

    La feuille QSS stylise `QTableWidget::item` : Qt ignore alors le fond
    propre à chaque case, d'où ce délégué pour la matrice de confusion.
    """

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:  # type: ignore[override]
        brush = index.data(Qt.ItemDataRole.BackgroundRole)
        if isinstance(brush, QBrush | QColor):
            painter.fillRect(option.rect.adjusted(1, 1, -1, -1), brush)
        super().paint(painter, option, index)


class TrainingPage(Page):
    """Choix des sessions et du classifieur, validation LOSO, enregistrement du modèle.

    Le calcul tourne dans un `TrainingWorker` ; le modèle n'est enregistré
    (et ne devient le modèle actif) que sur demande.
    """

    model_saved = pyqtSignal(object)  # Path du modèle enregistré

    def __init__(self, config: Config, palette: Palette, parent: QWidget | None = None) -> None:
        super().__init__("Entraînement", "Validation par session (leave-one-session-out)", parent)
        self._cfg = config
        self._palette = palette
        self._sessions: list[SessionSummary] = []
        self._worker: TrainingWorker | None = None
        self._outcome: TrainingOutcome | None = None
        self._saved_model_id: str | None = None

        self._classifier = Segmented(
            list(CLASSIFIERS.items()),
            config.classifier if config.classifier in CLASSIFIERS else "lda",
        )
        self._classifier.set_tooltip("lda", tip_html(*glossary.lda()))
        self._classifier.set_tooltip("svm", tip_html(*glossary.linear_svm(config)))
        self.actions.addWidget(self._classifier)
        self.actions.addWidget(InfoTip(*glossary.classifiers(config)))
        self._show_btn = QPushButton("Le modèle en action")
        self._show_btn.setToolTip("Rejouer l'animation du dernier entraînement")
        self._show_btn.setEnabled(False)
        self._show_btn.clicked.connect(self.show_model_in_action)
        self.actions.addWidget(self._show_btn)
        self._dialog: TrainingDialog | None = None
        self._train_btn = QPushButton("Entraîner")
        self._train_btn.setObjectName("Primary")
        self._train_btn.clicked.connect(self.start_training)
        self.actions.addWidget(self._train_btn)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        body = QVBoxLayout(inner)
        body.setContentsMargins(0, 0, 4, 0)
        body.setSpacing(16)
        body.addWidget(self._build_sessions_card())
        body.addLayout(self._build_stats())
        body.addLayout(self._build_results())
        body.addWidget(self._build_history_card())
        body.addStretch()
        scroll.setWidget(inner)
        self.content.addWidget(scroll, stretch=1)

        self._show_outcome(None)
        self.apply_palette(palette)

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_sessions_card(self) -> Card:
        card = Card("Sessions d'entraînement")
        self._coverage_pill = StatusPill()
        card.header.addWidget(self._coverage_pill)
        self._sessions_text = QLabel()
        self._sessions_text.setObjectName("Muted")
        self._sessions_text.setWordWrap(True)
        card.body.addWidget(self._sessions_text)
        table = _table(["Session", "Source", "Durée", "Gestes", "Notes"])
        header = table.horizontalHeader()
        for col in range(4):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        table.itemChanged.connect(self._on_session_toggled)
        self._sessions_table = table
        card.body.addWidget(table)

        progress_row = QHBoxLayout()
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        self._progress.setVisible(False)
        progress_row.addWidget(self._progress, stretch=1)
        self._progress_text = QLabel()
        self._progress_text.setObjectName("Muted")
        progress_row.addWidget(self._progress_text, stretch=2)
        card.body.addLayout(progress_row)
        return card

    def _build_stats(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(16)
        self.accuracy_card = StatCard("Précision LOSO")
        self.balanced_card = StatCard("Précision équilibrée")
        self.accuracy_card.add_info(*glossary.loso())
        self.balanced_card.add_info(*glossary.balanced_accuracy())
        self.worst_card = StatCard("Session la plus faible")
        self.windows_card = StatCard("Fenêtres testées")
        for card in (self.accuracy_card, self.balanced_card, self.worst_card, self.windows_card):
            row.addWidget(card, stretch=1)
        return row

    def _build_results(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(16)

        folds = Card("Précision par session")
        self._folds_table = _table(["Session", "Fenêtres", "Précision", "Équilibrée"])
        self._folds_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        folds.body.addWidget(self._folds_table)
        self._folds_note = QLabel()
        self._folds_note.setObjectName("Muted")
        self._folds_note.setWordWrap(True)
        folds.body.addWidget(self._folds_note)
        folds.body.addStretch()
        row.addWidget(folds, stretch=2)

        confusion = Card("Matrice de confusion")
        hint = QLabel("Lignes : geste demandé · colonnes : geste prédit · % de chaque ligne")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        confusion.body.addWidget(hint)
        self._confusion_table = _table([])
        self._confusion_table.verticalHeader().setVisible(True)
        self._confusion_table.setItemDelegate(HeatDelegate(self._confusion_table))
        self._confusion_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        confusion.body.addWidget(self._confusion_table)
        confusion.body.addStretch()
        row.addWidget(confusion, stretch=3)
        return row

    def _build_history_card(self) -> Card:
        card = Card("Précision LOSO par version de modèle")
        self._save_btn = QPushButton("Enregistrer le modèle")
        self._save_btn.setObjectName("Primary")
        self._save_btn.clicked.connect(self.save_model)
        card.header.addWidget(self._save_btn)
        self._model_text = QLabel()
        self._model_text.setObjectName("Muted")
        self._model_text.setWordWrap(True)
        card.body.addWidget(self._model_text)
        self._history_plot = AccuracyPlot()
        self._history_plot.setFixedHeight(220)
        card.body.addWidget(self._history_plot)
        return card

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def refresh_sessions(self) -> None:
        """Relit la liste des sessions ; garde les choix des sessions déjà affichées."""
        previous = {s.session_id: checked for s, checked in self._checked_states()}
        self._sessions = list_sessions(self._cfg.sessions_dir)
        # Sans vraie session, les sessions simulées sont cochées : de quoi essayer la chaîne.
        has_real = any(s.source not in SIMULATED_SOURCES for s in self._sessions)
        table = self._sessions_table
        table.blockSignals(True)
        table.setRowCount(len(self._sessions))
        for r, s in enumerate(self._sessions):
            first = _item(fmt_date(s.created_at) if s.created_at else s.session_id, center=False)
            first.setFlags(first.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            simulated = s.source in SIMULATED_SOURCES
            default = not s.metadata_error and (not simulated or not has_real)
            checked = previous.get(s.session_id, default)
            first.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            if s.source in SIMULATED_SOURCES:
                first.setToolTip("Session simulée : le signal ne dépend pas du geste demandé.")
            table.setItem(r, 0, first)
            table.setItem(r, 1, _item(s.source or "—"))
            table.setItem(r, 2, _item(fmt_duration(s.duration_s) if s.duration_s else "—"))
            gestures = ", ".join(gesture_name(g) for g in s.gestures) or "—"
            table.setItem(r, 3, _item(gestures, center=False))
            table.setItem(r, 4, _item(s.notes.replace("\n", " "), center=False))
        table.blockSignals(False)
        _fit_height(table)
        table.setVisible(bool(self._sessions))
        self._update_selection_state()

    def _checked_states(self) -> list[tuple[SessionSummary, bool]]:
        out = []
        for r, s in enumerate(self._sessions):
            item = self._sessions_table.item(r, 0)
            out.append((s, item is not None and item.checkState() == Qt.CheckState.Checked))
        return out

    def selected_sessions(self) -> list[SessionSummary]:
        """Sessions cochées."""
        return [s for s, checked in self._checked_states() if checked]

    def set_selected(self, session_ids: set[str]) -> None:
        """Coche exactement les sessions de `session_ids`."""
        table = self._sessions_table
        for r, s in enumerate(self._sessions):
            state = (
                Qt.CheckState.Checked if s.session_id in session_ids else Qt.CheckState.Unchecked
            )
            item = table.item(r, 0)
            if item is not None:
                item.setCheckState(state)

    def _on_session_toggled(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._update_selection_state()

    def _update_selection_state(self) -> None:
        selected = self.selected_sessions()
        cfg = self._cfg
        cov = compute_coverage(
            selected, cfg.gestures, cfg.min_sessions_for_training, cfg.min_session_days
        )
        n, days = len(selected), len(cov.days)
        if not self._sessions:
            self._coverage_pill.set_state("Aucune session", "neutral")
            text = "Aucune session enregistrée : commencez par la page Enregistrement."
        elif n == 0:
            self._coverage_pill.set_state("Aucune session cochée", "error")
            text = "Cochez au moins une session."
        elif n == 1:
            self._coverage_pill.set_state("Essai", "warn")
            text = (
                "1 session cochée : le modèle sera entraîné sans validation (pas de précision "
                "LOSO). Il en faut au moins 2 pour mesurer la précision."
            )
        elif cov.ready:
            self._coverage_pill.set_state("Objectif atteint", "ok")
            text = f"{n} sessions sur {days} jours cochées."
        else:
            self._coverage_pill.set_state("Sélection limitée", "warn")
            text = (
                f"{n} sessions sur {days} jour{'s' if days > 1 else ''} cochées : la précision "
                f"sera moins fiable (objectif : {cov.min_sessions} sessions sur "
                f"{cov.min_days} jours, chaque geste dans chacune)."
            )
        if any(s.source in SIMULATED_SOURCES for s in selected):
            text += (
                " Sessions simulées incluses : leur signal ne dépend pas du geste, le modèle "
                "servira seulement à essayer la chaîne."
            )
        self._sessions_text.setText(text)
        self._train_btn.setEnabled(n >= 1 and not self.is_training)

    # ------------------------------------------------------------------
    # Entraînement
    # ------------------------------------------------------------------

    @property
    def is_training(self) -> bool:
        """Vrai pendant un entraînement."""
        return self._worker is not None and self._worker.isRunning()

    @property
    def outcome(self) -> TrainingOutcome | None:
        """Dernier entraînement réussi (enregistré ou non)."""
        return self._outcome

    def start_training(self) -> bool:
        """Lance l'entraînement sur les sessions cochées ; False s'il ne peut pas démarrer."""
        selected = self.selected_sessions()
        if self.is_training or not selected:
            return False
        worker = TrainingWorker(
            [s.csv_path for s in selected], self._classifier.current(), self._cfg
        )
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(self._on_succeeded)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        dialog = self.training_dialog
        dialog.attach(worker, self._classifier.current(), len(selected))
        dialog.show()
        dialog.raise_()
        self._set_busy(True)
        self._progress_text.setText("Préparation…")
        worker.start()
        return True

    def _set_busy(self, busy: bool) -> None:
        self._train_btn.setEnabled(not busy and bool(self.selected_sessions()))
        self._classifier.setEnabled(not busy)
        self._sessions_table.setEnabled(not busy)
        self._save_btn.setEnabled(not busy and self._can_save())
        self._progress.setVisible(busy)
        if busy:
            self._progress.setValue(0)

    def _on_progress(self, step: int, total: int, message: str) -> None:
        self._progress.setRange(0, total)
        self._progress.setValue(step)
        self._progress_text.setText(message)

    def _on_succeeded(self, outcome: TrainingOutcome) -> None:
        self._outcome = outcome
        self._saved_model_id = None
        self._progress_text.setText(
            f"Terminé : {CLASSIFIERS[outcome.model.classifier]} sur "
            f"{len(outcome.sessions)} session{'s' if len(outcome.sessions) > 1 else ''}."
        )
        self._show_outcome(outcome)
        self._show_btn.setEnabled(True)

    def _on_failed(self, message: str) -> None:
        self._progress_text.setText(f"Échec : {message}")

    def _on_worker_finished(self) -> None:
        if self.sender() is self._worker:
            self._worker = None
            self._set_busy(False)
            self._update_selection_state()

    @property
    def training_dialog(self) -> TrainingDialog:
        """Fenêtre d'entraînement (créée à la première utilisation)."""
        if self._dialog is None:
            self._dialog = TrainingDialog(self._palette, self)
        return self._dialog

    def show_model_in_action(self) -> None:
        """Rouvre la fenêtre et rejoue la démonstration du dernier entraînement."""
        if self._outcome is None or self.is_training:
            return
        dialog = self.training_dialog
        dialog.show_outcome(self._outcome)
        dialog.show()
        dialog.raise_()

    def wait_for_training(self, timeout_ms: int = 60000) -> None:
        """Attend la fin de l'entraînement en cours (tests, fermeture)."""
        if self._worker is not None:
            self._worker.wait(timeout_ms)

    # ------------------------------------------------------------------
    # Résultats
    # ------------------------------------------------------------------

    def _show_outcome(self, outcome: TrainingOutcome | None) -> None:
        result = outcome.loso if outcome else None
        self._fill_stats(result)
        self._fill_folds(result)
        self._fill_confusion(result)
        self._update_model_text()
        self._save_btn.setEnabled(self._can_save())

    def _fill_stats(self, result: LosoResult | None) -> None:
        if result is None:
            trained = self._outcome is not None
            self.accuracy_card.set_value(
                "—",
                "Une seule session : pas de validation" if trained else "Lancez un entraînement",
            )
            self.balanced_card.set_value("—", "Moyenne des rappels par geste")
            self.worst_card.set_value("—", "")
            self.windows_card.set_value("—", "")
            return
        self.accuracy_card.set_value(
            fmt_pct(result.accuracy), f"Toutes sessions · {CLASSIFIERS[result.classifier]}"
        )
        self.balanced_card.set_value(
            fmt_pct(result.balanced_accuracy), "Moyenne des rappels par geste"
        )
        worst = result.worst_fold
        assert worst is not None
        self.worst_card.set_value(fmt_pct(worst.accuracy), worst.session_id)
        self.windows_card.set_value(
            fmt_int(result.n_windows), f"{len(result.classes)} classes · {len(result.folds)} plis"
        )

    def _fill_folds(self, result: LosoResult | None) -> None:
        table = self._folds_table
        folds = result.folds if result else []
        table.setRowCount(len(folds))
        for r, f in enumerate(folds):
            table.setItem(r, 0, _item(f.session_id, center=False))
            table.setItem(r, 1, _item(fmt_int(f.n_windows)))
            table.setItem(r, 2, _item(fmt_pct(f.accuracy)))
            table.setItem(r, 3, _item(fmt_pct(f.balanced_accuracy)))
        _fit_height(table)
        table.setVisible(bool(folds))
        unseen = [f for f in folds if f.unseen_classes]
        notes = [
            f"{f.session_id} : {', '.join(gesture_name(c) for c in f.unseen_classes)} "
            "absent(s) des autres sessions, donc jamais reconnu(s) en test."
            for f in unseen
        ]
        if not folds:
            notes = ["Chaque session est testée avec un modèle entraîné sur les autres."]
            if self._outcome is not None:
                notes = ["Avec une seule session, aucune n'est disponible pour le test."]
        self._folds_note.setText(" ".join(notes))

    def _fill_confusion(self, result: LosoResult | None) -> None:
        table = self._confusion_table
        if result is None:
            table.setRowCount(0)
            table.setColumnCount(0)
            table.setVisible(False)
            return
        names = [gesture_name(c) for c in result.classes]
        n = len(names)
        table.setRowCount(n)
        table.setColumnCount(n)
        table.setHorizontalHeaderLabels(names)
        table.setVerticalHeaderLabels(names)
        support = result.confusion.sum(axis=1)
        base = QColor(self._palette.highlight)
        for r in range(n):
            for c in range(n):
                count = int(result.confusion[r, c])
                share = count / support[r] if support[r] else 0.0
                item = _item(f"{100 * share:.0f}" if count else "·")
                item.setToolTip(f"{names[r]} → {names[c]} : {fmt_int(count)} fenêtres")
                if count:
                    color = QColor(base)
                    color.setAlphaF(MAX_CONFUSION_ALPHA * share)
                    item.setBackground(color)
                if r == c:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(r, c, item)
        _fit_height(table)
        table.setVisible(True)

    # ------------------------------------------------------------------
    # Modèle
    # ------------------------------------------------------------------

    def _can_save(self) -> bool:
        return self._outcome is not None and self._saved_model_id != self._outcome.model.model_id

    def save_model(self) -> Path | None:
        """Enregistre le dernier modèle entraîné ; il devient le modèle actif."""
        if not self._can_save():
            return None
        assert self._outcome is not None
        model = self._outcome.model
        try:
            path = save_model(model, self._cfg.models_dir)
        except OSError as exc:
            self._model_text.setText(f"Enregistrement impossible : {exc}")
            return None
        self._saved_model_id = model.model_id
        self._save_btn.setEnabled(False)
        self.refresh_history()
        self.model_saved.emit(path)
        return path

    def refresh_history(self) -> None:
        """Relit l'historique des modèles et met à jour la courbe."""
        self._history_plot.set_history(read_history(self._cfg.models_dir))
        self._update_model_text()

    def _update_model_text(self) -> None:
        history = read_history(self._cfg.models_dir)
        parts = []
        if history:
            last = history[-1]
            parts.append(
                f"Modèle actif : {CLASSIFIERS.get(last.classifier, last.classifier)} du "
                f"{fmt_date(last.date)}, {len(last.sessions)} sessions, LOSO "
                f"{fmt_pct(last.loso_accuracy)}."
            )
        else:
            parts.append("Aucun modèle enregistré.")
        if self._outcome is not None and self._can_save():
            parts.append("Le dernier entraînement n'est pas encore enregistré.")
        self._model_text.setText(" ".join(parts))

    # ------------------------------------------------------------------

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs de la courbe et de la matrice de confusion."""
        self._palette = palette
        self._history_plot.apply_palette(palette)
        if self._dialog is not None:
            self._dialog.apply_palette(palette)
        if self._outcome is not None:
            self._fill_confusion(self._outcome.loso)

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Relit sessions et historique à chaque affichage."""
        super().showEvent(event)
        if not self.is_training:
            self.refresh_sessions()
        self.refresh_history()
