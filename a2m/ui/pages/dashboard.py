"""Page « Tableau de bord » : état de l'acquisition et blocs de suivi."""

from datetime import datetime

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.coverage import Coverage, compute_coverage
from a2m.core.ml import (
    CLASSIFIERS,
    GestureEstimate,
    LinearModel,
    active_model_path,
    gesture_estimates,
    read_history,
)
from a2m.core.sessions import list_sessions
from a2m.ui.acquisition_controller import AcquisitionController, AcquisitionStats, SourceInfo
from a2m.ui.formatting import fmt_day_time, fmt_duration, fmt_float, fmt_hz, fmt_int
from a2m.ui.gestures import gesture_name
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import PALETTE, Palette
from a2m.ui.widgets.accuracy_plot import AccuracyPlot
from a2m.ui.widgets.card import Card, StatCard
from a2m.ui.widgets.status_pill import StatusPill

MAX_COVERAGE_SESSIONS = 5  # colonnes de sessions affichées (les plus récentes)
ESTIMATE_HEADER = "Estimation"


def _date(model: LinearModel) -> datetime | None:
    try:
        return datetime.fromisoformat(model.trained_at)
    except ValueError:
        return None


def estimate_level(recall: float, cfg: Config) -> str:
    """« ok », « warn » ou « error » selon les seuils de la configuration."""
    if recall >= cfg.gesture_reliable:
        return "ok"
    return "warn" if recall >= cfg.gesture_fragile else "error"


def estimate_tooltip(est: GestureEstimate) -> str:
    """Explication d'une estimation, en clair."""
    text = (
        f"{100 * est.recall:.0f} % des fenêtres de ce geste reconnues sur des sessions que "
        f"le modèle n'avait jamais vues ({est.n_windows} fenêtres testées)."
    )
    if est.confused_with is not None and est.confused_share >= 0.01:
        text += (
            f"\nConfusion la plus fréquente : pris pour {gesture_name(est.confused_with)} "
            f"({100 * est.confused_share:.0f} %)."
        )
    return text


def coverage_needs(cov: Coverage) -> str:
    """Ce qui manque pour atteindre l'objectif, en clair."""
    needs = []
    n, days = len(cov.sessions), len(cov.days)
    if n < cov.min_sessions:
        k = cov.min_sessions - n
        needs.append(f"encore {k} session{'s' if k > 1 else ''}")
    if days < cov.min_days:
        k = cov.min_days - days
        needs.append(f"{k} jour{'s' if k > 1 else ''} de plus")
    if n >= cov.min_sessions and cov.missing:
        needs.append("gestes absents de certaines sessions")
    return ", ".join(needs) or "objectif presque atteint"


class DashboardPage(Page):
    """Vue d'ensemble : source, débit mesuré, volume reçu, modèle actif, suivi.

    La couverture des gestes × sessions et l'historique des modèles sont
    relus à chaque affichage.
    """

    navigate_requested = pyqtSignal(str)  # clé de page

    def __init__(
        self,
        config: Config,
        controller: AcquisitionController,
        palette: Palette = PALETTE,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("Tableau de bord", "Vue d'ensemble du banc d'essai", parent)
        self._cfg = config
        self._palette = palette
        self._coverage: Coverage | None = None
        self._estimates: dict[str, GestureEstimate] = {}
        self._estimate_model: LinearModel | None = None

        live_btn = QPushButton("Ouvrir le signal live")
        live_btn.clicked.connect(lambda: self.navigate_requested.emit("live"))
        self.actions.addWidget(live_btn)

        rec_btn = QPushButton("Nouvelle session")
        rec_btn.setObjectName("Primary")
        rec_btn.clicked.connect(lambda: self.navigate_requested.emit("record"))
        self.actions.addWidget(rec_btn)

        self._build_stats()
        self._build_tracking()
        self.content.addStretch()

        controller.started.connect(self._on_started)
        controller.stopped.connect(self._on_stopped)
        controller.stats_updated.connect(self._on_stats)
        controller.connected.connect(lambda: self._source_pill.set_state("En cours", "ok"))
        self._on_stopped()

    def _build_stats(self) -> None:
        grid = QGridLayout()
        grid.setSpacing(16)
        self.source_card = StatCard("Source")
        self._source_pill = StatusPill()
        self.source_card.body.insertWidget(0, self._source_pill)
        self.fs_card = StatCard("Fréquence mesurée")
        self.samples_card = StatCard("Échantillons reçus")
        self.model_card = StatCard("Modèle actif", "—", "Aucun modèle enregistré")
        for col, card in enumerate(
            [self.source_card, self.fs_card, self.samples_card, self.model_card]
        ):
            grid.addWidget(card, 0, col)
            grid.setColumnStretch(col, 1)
        self.content.addLayout(grid)

    def _build_tracking(self) -> None:
        row = QHBoxLayout()
        row.setSpacing(16)
        loso = Card("Précision LOSO par version de modèle")
        self._loso_empty = QLabel(
            "La courbe de précision (validation par session) apparaîtra ici "
            "après le premier modèle enregistré depuis la page Entraînement."
        )
        self._loso_empty.setObjectName("Placeholder")
        self._loso_empty.setWordWrap(True)
        loso.body.addWidget(self._loso_empty)
        self.loso_plot = AccuracyPlot()
        loso.body.addWidget(self.loso_plot, stretch=1)
        train_btn = QPushButton("Ouvrir l'entraînement")
        train_btn.clicked.connect(lambda: self.navigate_requested.emit("training"))
        loso.header.addWidget(train_btn)
        row.addWidget(loso, stretch=2)
        row.addWidget(self._build_coverage_card(), stretch=3)
        self.content.addLayout(row)

    def _build_coverage_card(self) -> Card:
        card = Card("Couverture des gestes")
        self._coverage_pill = StatusPill()
        card.header.addWidget(self._coverage_pill)
        self._coverage_text = QLabel()
        self._coverage_text.setObjectName("Muted")
        self._coverage_text.setWordWrap(True)
        card.body.addWidget(self._coverage_text)

        table = QTableWidget(0, 0)
        table.verticalHeader().setDefaultSectionSize(32)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        table.setShowGrid(False)
        table.horizontalHeader().setHighlightSections(False)
        table.verticalHeader().setHighlightSections(False)
        table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._coverage_table = table
        card.body.addWidget(table)

        footer = QHBoxLayout()
        self._coverage_note = QLabel()
        self._coverage_note.setObjectName("Muted")
        self._coverage_note.setWordWrap(True)
        footer.addWidget(self._coverage_note, stretch=1)
        footer.addStretch()
        self._coverage_btn = QPushButton()
        self._coverage_btn.clicked.connect(self._on_coverage_action)
        footer.addWidget(self._coverage_btn)
        card.body.addLayout(footer)
        return card

    # ------------------------------------------------------------------
    # Couverture des gestes
    # ------------------------------------------------------------------

    @property
    def coverage(self) -> Coverage | None:
        """Dernière couverture calculée."""
        return self._coverage

    @property
    def estimates(self) -> dict[str, GestureEstimate]:
        """Estimation par geste du modèle actif ({} sans modèle ou sans validation)."""
        return self._estimates

    def _load_estimates(self) -> None:
        self._estimate_model, self._estimates = None, {}
        path = active_model_path(self._cfg.models_dir)
        if path is None:
            return
        try:
            self._estimate_model = LinearModel.load(path)
        except (OSError, ValueError, TypeError, KeyError):
            return
        self._estimates = gesture_estimates(self._estimate_model)

    def _estimate_note(self, cov: Coverage) -> str:
        """Origine de l'estimation et ce qui la rend incomplète."""
        model = self._estimate_model
        if model is None:
            return "Estimation par geste : après le premier modèle enregistré."
        if not self._estimates:
            if model.loso_accuracy is None:
                return "Estimation impossible : modèle entraîné sur une seule session."
            return "Réentraînez le modèle pour estimer chaque geste."
        known = set(model.sessions)
        new = sum(1 for s in cov.sessions if s.session_id not in known)
        note = f"Estimation : validation par session du modèle du {fmt_day_time(_date(model))}"
        if new:
            note += f", {new} session{'s' if new > 1 else ''} plus récente{'s' if new > 1 else ''}"
            note += " pas encore prise" + ("s" if new > 1 else "") + " en compte"
        return note + "."

    def refresh_coverage(self) -> None:
        """Relit les sessions et le modèle actif, puis met à jour la carte de couverture."""
        cfg = self._cfg
        self._load_estimates()
        sessions = list_sessions(cfg.sessions_dir)
        cov = compute_coverage(
            sessions, cfg.gestures, cfg.min_sessions_for_training, cfg.min_session_days
        )
        self._coverage = cov
        n, days = len(cov.sessions), len(cov.days)
        goal = f"objectif : {cov.min_sessions} sessions sur {cov.min_days} jours"
        if n == 0:
            self._coverage_pill.set_state("Aucune session", "neutral")
            self._coverage_text.setText(f"Aucune session enregistrée · {goal}.")
        elif cov.ready:
            self._coverage_pill.set_state("Prêt pour l'entraînement", "ok")
            self._coverage_text.setText(
                f"{n} sessions sur {days} jours · chaque geste dans au moins "
                f"{cov.min_sessions} sessions."
            )
        else:
            self._coverage_pill.set_state("À compléter", "warn")
            done = f"{n} session{'s' if n > 1 else ''} sur {days} jour{'s' if days > 1 else ''}"
            self._coverage_text.setText(f"{done} · {coverage_needs(cov)} ({goal}).")
        self._fill_coverage_table(cov)
        self._coverage_btn.setText("Voir les sessions" if n else "Nouvelle session")
        shown = min(n, MAX_COVERAGE_SESSIONS)
        notes = [f"{shown} sessions les plus récentes sur {n}."] if n > shown else []
        if n:
            notes.append(self._estimate_note(cov))
        self._coverage_note.setText(" ".join(notes))

    def _fill_coverage_table(self, cov: Coverage) -> None:
        table = self._coverage_table
        sessions = cov.sessions[:MAX_COVERAGE_SESSIONS]
        table.setVisible(bool(cov.sessions))
        table.setRowCount(len(cov.gestures))
        table.setColumnCount(len(sessions) + 2)
        headers = [fmt_day_time(s.created_at) for s in sessions] + ["Total", ESTIMATE_HEADER]
        table.setHorizontalHeaderLabels(headers)
        table.setVerticalHeaderLabels([gesture_name(g) for g in cov.gestures])
        faint = QColor(self._palette.text_faint)
        for r, gesture in enumerate(cov.gestures):
            values = list(cov.counts[r][: len(sessions)]) + [cov.totals[r]]
            for c, value in enumerate(values):
                item = QTableWidgetItem(str(value) if value else "—")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if not value:
                    item.setForeground(faint)
                if c == len(values) - 1:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(r, c, item)
            table.setItem(r, len(values), self._estimate_item(gesture))
            missing = cov.sessions_with(gesture) < cov.min_sessions
            header = QTableWidgetItem(gesture_name(gesture))
            if missing:
                header.setToolTip(
                    f"Présent dans {cov.sessions_with(gesture)} session(s) sur "
                    f"{cov.min_sessions} demandées"
                )
            table.setVerticalHeaderItem(r, header)
        header_h = table.horizontalHeader().sizeHint().height()
        table.setFixedHeight(header_h + 32 * len(cov.gestures) + 2 * table.frameWidth())

    def _estimate_item(self, gesture: str) -> QTableWidgetItem:
        """Cellule « Estimation » : rappel LOSO coloré selon sa fiabilité."""
        est = self._estimates.get(gesture)
        item = QTableWidgetItem()
        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        if est is None:
            item.setText("—")
            item.setForeground(QColor(self._palette.text_faint))
            model = self._estimate_model
            if model is not None and self._estimates and gesture not in model.classes:
                item.setToolTip("Geste absent du modèle actif : entraînez avec ses sessions.")
            elif model is not None and self._estimates:
                item.setToolTip("Geste jamais testé en validation par session.")
            return item
        level = estimate_level(est.recall, self._cfg)
        color = {
            "ok": self._palette.success,
            "warn": self._palette.warning,
            "error": self._palette.danger,
        }[level]
        word = {"ok": "fiable", "warn": "moyen", "error": "fragile"}[level]
        item.setText(f"{100 * est.recall:.0f} % · {word}")
        item.setForeground(QColor(color))
        item.setToolTip(estimate_tooltip(est))
        return item

    def _on_coverage_action(self) -> None:
        self.navigate_requested.emit(
            "sessions" if self._coverage and self._coverage.sessions else "record"
        )

    def refresh_models(self) -> None:
        """Relit l'historique des modèles : modèle actif et courbe de précision."""
        history = read_history(self._cfg.models_dir)
        self.loso_plot.set_history(history)
        has_points = self.loso_plot.n_points > 0
        self.loso_plot.setVisible(has_points)
        self._loso_empty.setVisible(not has_points)
        if not history:
            self.model_card.set_value("—", "Aucun modèle enregistré")
            return
        last = history[-1]
        accuracy = "—" if last.loso_accuracy is None else f"{100 * last.loso_accuracy:.0f} %"
        self.model_card.set_value(
            accuracy,
            f"{CLASSIFIERS.get(last.classifier, last.classifier)} · {fmt_day_time(last.date)} · "
            f"{len(last.sessions)} sessions",
        )

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs de la courbe de précision."""
        self._palette = palette
        self.loso_plot.apply_palette(palette)

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Relit sessions et modèles à chaque affichage (nouvelles séances, entraînements)."""
        super().showEvent(event)
        self.refresh_coverage()
        self.refresh_models()

    # ------------------------------------------------------------------

    def _on_started(self, info: SourceInfo) -> None:
        self._source_pill.set_state("Connexion…", "neutral")
        self.source_card.set_value(
            info.label, f"{info.n_channels} voies · {fmt_float(info.fs, 0)} Hz nominal"
        )
        self.fs_card.set_value("—", "Mesure en cours…")
        self.samples_card.set_value("0", "Durée 00:00:00")

    def _on_stopped(self) -> None:
        self._source_pill.set_state("Arrêtée", "neutral")
        self.source_card.set_value("Aucune", "Démarrez une source depuis le signal live")
        if self.fs_card.value_text() == "—":
            self.fs_card.set_value("—", "Aucune acquisition en cours")
        if self.samples_card.value_text() == "—":
            self.samples_card.set_value("—", "Depuis le dernier démarrage")

    def _on_stats(self, stats: AcquisitionStats) -> None:
        self.fs_card.set_value(fmt_hz(stats.measured_fs), "Moyenne glissante sur 2 s")
        self.samples_card.set_value(
            fmt_int(stats.total_samples), f"Durée {fmt_duration(stats.elapsed_s)}"
        )
