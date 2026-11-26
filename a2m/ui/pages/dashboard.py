"""Page « Tableau de bord » : état de l'acquisition et blocs de suivi."""

from datetime import datetime
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.coverage import Coverage, compute_coverage
from a2m.core.ml import (
    CLASSIFIERS,
    GestureEstimate,
    LinearModel,
    active_model_path,
    estimates_from_confusion,
    gesture_estimates,
    load_sessions,
    loso,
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
from a2m.ui.widgets.gesture_accuracy import GestureAccuracyList, GestureRow
from a2m.ui.widgets.spinner import Spinner
from a2m.ui.widgets.status_pill import StatusPill

CONFUSION_MIN_SHARE = 0.05  # confusion signalée à partir de 5 % des fenêtres


def _date(model: LinearModel) -> datetime | None:
    try:
        return datetime.fromisoformat(model.trained_at)
    except ValueError:
        return None


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'s' if n > 1 else ''}"


def estimate_level(recall: float, cfg: Config) -> str:
    """« ok », « warn » ou « error » selon les seuils de la configuration."""
    if recall >= cfg.gesture_reliable:
        return "ok"
    return "warn" if recall >= cfg.gesture_fragile else "error"


def confusion_text(est: GestureEstimate) -> str:
    """Confusion principale d'un geste, en clair."""
    if est.confused_with is None or est.confused_share < CONFUSION_MIN_SHARE:
        return "Aucune confusion notable"
    share = 100 * est.confused_share
    return f"Souvent pris pour {gesture_name(est.confused_with)} · {share:.0f} %"


class EstimateWorker(QThread):
    """Validation par session en arrière-plan, pour estimer chaque geste sans modèle à jour."""

    done = pyqtSignal(object, object, object)  # clé, classes, confusion
    failed = pyqtSignal(object, str)  # clé, message

    def __init__(self, key: tuple, paths: list[Path], kind: str, config: Config) -> None:
        super().__init__()
        self.key = key
        self._paths = paths
        self._kind = kind
        self._cfg = config

    def run(self) -> None:
        """Lit les sessions puis lance la validation ; toute erreur passe par `failed`."""
        try:
            result = loso(load_sessions(self._paths, self._cfg), self._kind, self._cfg)
        except Exception as exc:  # message affiché tel quel
            self.failed.emit(self.key, str(exc))
            return
        self.done.emit(self.key, result.classes, result.confusion)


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
        self._pending = False  # estimation en cours en arrière-plan
        self._note = ""
        self._worker: EstimateWorker | None = None
        self._cache: dict[tuple, tuple[list[str], object]] = {}  # clé → (classes, confusion)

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
        card = Card("Précision attendue par geste")
        self._coverage_pill = StatusPill()
        card.header.addWidget(self._coverage_pill)
        self._coverage_btn = QPushButton("Voir les sessions")
        self._coverage_btn.clicked.connect(self._on_coverage_action)
        card.header.addWidget(self._coverage_btn)

        self.gesture_list = GestureAccuracyList(
            self._palette, (self._cfg.gesture_fragile, self._cfg.gesture_reliable)
        )
        card.body.addWidget(self.gesture_list)
        card.body.addStretch()

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self._estimate_spinner = Spinner(self._palette, size=16)
        self._estimate_spinner.setVisible(False)
        footer.addWidget(self._estimate_spinner)
        self._coverage_note = QLabel()
        self._coverage_note.setObjectName("Muted")
        self._coverage_note.setWordWrap(True)
        footer.addWidget(self._coverage_note, stretch=1)
        card.body.addLayout(footer)
        return card

    # ------------------------------------------------------------------
    # Précision attendue par geste
    # ------------------------------------------------------------------

    @property
    def coverage(self) -> Coverage | None:
        """Dernière couverture calculée."""
        return self._coverage

    @property
    def estimates(self) -> dict[str, GestureEstimate]:
        """Estimation affichée pour chaque geste ({} si aucune)."""
        return self._estimates

    @property
    def is_estimating(self) -> bool:
        """Une validation est en cours en arrière-plan."""
        return self._worker is not None and self._worker.isRunning()

    def refresh_coverage(self) -> None:
        """Relit sessions et modèle actif, puis met à jour les lignes des gestes."""
        cfg = self._cfg
        cov = compute_coverage(
            list_sessions(cfg.sessions_dir),
            cfg.gestures,
            cfg.min_sessions_for_training,
            cfg.min_session_days,
        )
        self._coverage = cov
        self._update_pill(cov)
        self._coverage_btn.setText("Voir les sessions" if cov.sessions else "Nouvelle session")
        self._update_estimates(cov)
        self._show_rows(cov)

    def _update_pill(self, cov: Coverage) -> None:
        n = len(cov.sessions)
        if n == 0:
            self._coverage_pill.set_state("Aucune session", "neutral")
        elif cov.ready:
            self._coverage_pill.set_state("Couverture complète", "ok")
        else:
            self._coverage_pill.set_state("À compléter", "warn")
        status = f"{_plural(n, 'session')} sur {_plural(len(cov.days), 'jour')}"
        if n and not cov.ready:
            status += f" : {coverage_needs(cov)}"
        self._coverage_pill.setToolTip(
            f"{status}.\nObjectif : {cov.min_sessions} sessions sur {cov.min_days} jours, "
            "chaque geste dans chacune."
        )

    def _load_model(self) -> LinearModel | None:
        path = active_model_path(self._cfg.models_dir)
        if path is None:
            return None
        try:
            return LinearModel.load(path)
        except (OSError, ValueError, TypeError, KeyError):
            return None

    def _update_estimates(self, cov: Coverage) -> None:
        """Estimation du modèle actif, sinon validation en arrière-plan sur les sessions."""
        model = self._load_model()
        self._estimates, self._pending = {}, False
        later = ""
        if model is not None:
            known = set(model.sessions)
            new = sum(1 for s in cov.sessions if s.session_id not in known)
            if new:
                later = (
                    f" · {_plural(new, 'session')} plus récente{'s' if new > 1 else ''} "
                    f"à intégrer en réentraînant"
                )

        if model is not None and model.loso_confusion is not None:
            self._estimates = gesture_estimates(model)
            kind = CLASSIFIERS.get(model.classifier, model.classifier)
            self._note = (
                f"Mesurée sur {_plural(len(model.sessions), 'session')} jamais vues par le "
                f"modèle ({kind} du {fmt_day_time(_date(model))}){later}"
            )
            return

        if model is not None:
            folder = Path(self._cfg.sessions_dir)
            paths = [folder / f"{sid}.csv" for sid in model.sessions]
            paths = [p for p in paths if p.exists()]
            kind = model.classifier
            scope = "sessions du modèle actif"
        else:
            paths = [Path(s.csv_path) for s in cov.sessions]
            kind = self._cfg.classifier
            scope = "sessions enregistrées"
        if len(paths) < 2:
            self._note = "Il faut au moins 2 sessions pour estimer la précision de chaque geste."
            return
        key = (tuple(sorted(str(p) for p in paths)), kind)
        cached = self._cache.get(key)
        if cached is not None:
            self._estimates = estimates_from_confusion(*cached)
            self._note = (
                f"Validation sur les {len(paths)} {scope}, chacune testée sans avoir "
                f"servi à l'entraînement{later}"
            )
            return
        self._pending = True
        self._note = f"Estimation en cours sur les {len(paths)} {scope}…"
        if self._worker is None or self._worker.key != key:
            self._start_worker(key, paths, kind)

    def _start_worker(self, key: tuple, paths: list[Path], kind: str) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait()
        worker = EstimateWorker(key, paths, kind, self._cfg)
        worker.done.connect(self._on_estimate_done)
        worker.failed.connect(self._on_estimate_failed)
        self._worker = worker
        worker.start()

    def _on_estimate_done(self, key: tuple, classes: object, confusion: object) -> None:
        self._cache[key] = (list(classes), confusion)  # type: ignore[call-overload]
        if self._coverage is not None:
            self._update_estimates(self._coverage)
            self._show_rows(self._coverage)

    def _on_estimate_failed(self, key: tuple, message: str) -> None:
        self._pending = False
        self._note = f"Estimation impossible : {message}"
        if self._coverage is not None:
            self._show_rows(self._coverage)

    def _show_rows(self, cov: Coverage) -> None:
        rest = self._cfg.rest_label
        gestures = [g for g in cov.gestures if g != rest]
        gestures += [g for g in self._estimates if g not in gestures and g != rest]
        if rest in self._estimates:
            gestures.append(rest)  # le repos en dernier
        rows = []
        for gesture in gestures:
            name = gesture_name(gesture)
            if gesture != rest and gesture in cov.gestures:
                reps = cov.totals[cov.gestures.index(gesture)]
                volume = f"{reps} rép. · {_plural(cov.sessions_with(gesture), 'session')}"
            else:
                volume = "entre les gestes"
            est = self._estimates.get(gesture)
            if est is not None:
                level = estimate_level(est.recall, self._cfg)
                rows.append(
                    GestureRow(gesture, name, est.recall, level, confusion_text(est), volume)
                )
                continue
            if self._pending:
                reason = "Estimation en cours…"
            elif self._estimates:
                reason = "Absent du modèle : entraînez avec ses sessions"
            else:
                reason = "Pas encore estimé"
            rows.append(GestureRow(gesture, name, None, "neutral", reason, volume))
        self.gesture_list.set_rows(rows)
        self._coverage_note.setText(self._note)
        self._estimate_spinner.setVisible(self._pending)

    def _on_coverage_action(self) -> None:
        self.navigate_requested.emit(
            "sessions" if self._coverage and self._coverage.sessions else "record"
        )

    def shutdown(self) -> None:
        """Attend la fin d'une estimation en cours (avant fermeture)."""
        if self._worker is not None:
            self._worker.wait()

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
