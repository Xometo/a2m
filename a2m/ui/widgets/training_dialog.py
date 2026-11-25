"""Fenêtre d'entraînement : étapes, réseau animé, progression et résultat."""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from a2m.core.ml import CLASSIFIERS
from a2m.ui.theme.palette import Palette
from a2m.ui.training_worker import TrainingOutcome, TrainingWorker
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.model_animation import ModelAnimation

STEPS = ("Lecture des sessions", "Validation par session", "Modèle final", "Démonstration")


def _pct(value: float | None) -> str:
    return "—" if value is None else f"{100 * value:.0f} %"


class TrainingDialog(QDialog):
    """Suit un entraînement en direct, puis montre de vraies fenêtres traverser le modèle.

    Non modale : la fermer n'interrompt pas l'entraînement, qui continue
    dans la page. Rouverte après coup (`show_outcome`), elle rejoue la
    démonstration du dernier modèle.
    """

    def __init__(self, palette: Palette, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Page")
        self.setWindowTitle("Entraînement du modèle")
        self.setModal(False)
        self.resize(1080, 720)
        self._n_sessions = 0
        self._folds = 0
        self._outcome: TrainingOutcome | None = None
        self._finished = False

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(16)

        self._title = QLabel("Entraînement")
        self._title.setObjectName("PageTitle")
        root.addWidget(self._title)
        self._subtitle = QLabel()
        self._subtitle.setObjectName("PageSubtitle")
        self._subtitle.setWordWrap(True)
        root.addWidget(self._subtitle)

        steps = QHBoxLayout()
        steps.setSpacing(24)
        self._steps: list[QLabel] = []
        for i, name in enumerate(STEPS):
            label = QLabel(f"{i + 1}  {name}")
            label.setObjectName("StepTodo")
            steps.addWidget(label)
            self._steps.append(label)
        steps.addStretch()
        root.addLayout(steps)

        card = Card(object_name="PlotCard")
        self.animation = ModelAnimation(palette)
        card.body.addWidget(self.animation)
        root.addWidget(card, stretch=1)

        bottom = QHBoxLayout()
        bottom.setSpacing(16)
        status = QVBoxLayout()
        status.setSpacing(6)
        self._progress = QProgressBar()
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        status.addWidget(self._progress)
        self._status = QLabel()
        self._status.setObjectName("Muted")
        self._status.setWordWrap(True)
        status.addWidget(self._status)
        bottom.addLayout(status, stretch=1)
        self._result = QLabel()
        self._result.setObjectName("StatValueSmall")
        bottom.addWidget(self._result)
        self._replay_btn = QPushButton("Rejouer")
        self._replay_btn.setEnabled(False)
        self._replay_btn.clicked.connect(self.replay)
        bottom.addWidget(self._replay_btn)
        self._close_btn = QPushButton("Masquer")
        self._close_btn.setObjectName("Primary")
        self._close_btn.clicked.connect(self.close)
        bottom.addWidget(self._close_btn)
        root.addLayout(bottom)

        self._demo_watch = QTimer(self)
        self._demo_watch.setInterval(200)
        self._demo_watch.timeout.connect(self._check_demo_end)

    # ------------------------------------------------------------------
    # Suivi d'un entraînement
    # ------------------------------------------------------------------

    @property
    def current_step(self) -> int:
        """Étape en cours (0 à 3), 4 une fois tout terminé."""
        for i, label in enumerate(self._steps):
            if label.objectName() != "StepDone":
                return i
        return len(self._steps)

    def attach(self, worker: TrainingWorker, classifier: str, n_sessions: int) -> None:
        """Suit `worker` (non démarré) depuis le début."""
        self._n_sessions = n_sessions
        self._folds = n_sessions if n_sessions >= 2 else 0
        self._outcome = None
        self._finished = False
        self._title.setText(f"Entraînement · {CLASSIFIERS.get(classifier, classifier)}")
        validation = (
            "validation par session (chacune sert une fois de test)"
            if self._folds
            else "une seule session : pas de validation"
        )
        self._subtitle.setText(
            f"{n_sessions} session{'s' if n_sessions > 1 else ''} · {validation}"
        )
        self._result.setText("")
        self._replay_btn.setEnabled(False)
        self._close_btn.setText("Masquer")
        self._progress.setRange(0, 1)
        self._progress.setValue(0)
        self._progress.setVisible(True)
        self._set_step(0)
        self.animation.start_learning()
        worker.progress.connect(self._on_progress)
        worker.fold_weights.connect(self._on_fold_weights)
        worker.succeeded.connect(self._on_succeeded)
        worker.failed.connect(self._on_failed)

    def _set_step(self, index: int) -> None:
        for i, label in enumerate(self._steps):
            name = "StepDone" if i < index else "StepActive" if i == index else "StepTodo"
            prefix = "✓" if i < index else str(i + 1)
            label.setText(f"{prefix}  {STEPS[i]}")
            if label.objectName() != name:
                label.setObjectName(name)
                label.style().unpolish(label)
                label.style().polish(label)

    def _on_progress(self, step: int, total: int, message: str) -> None:
        self._progress.setRange(0, total)
        self._progress.setValue(step)
        self._status.setText(message)
        n = self._n_sessions
        if step < n:
            self._set_step(0)
        elif step < n + self._folds:
            self._set_step(1)
        elif step < total:
            self._set_step(2)

    def _on_fold_weights(self, coef: object, classes: object, features: object) -> None:
        self.animation.show_weights(np.asarray(coef), list(classes), list(features))  # type: ignore[call-overload]
        self._status.setText(
            f"Validation : modèle {self.animation.folds_seen}/{self._folds} entraîné "
            "sans sa session de test"
        )

    def _on_succeeded(self, outcome: TrainingOutcome) -> None:
        self._outcome = outcome
        self._progress.setVisible(False)
        self._show_result(outcome)
        self._start_demo()

    def _on_failed(self, message: str) -> None:
        self._finished = True
        self.animation.stop()
        self._progress.setVisible(False)
        self._status.setText(f"Échec : {message}")
        self._close_btn.setText("Fermer")

    # ------------------------------------------------------------------
    # Résultat et démonstration
    # ------------------------------------------------------------------

    def show_outcome(self, outcome: TrainingOutcome) -> None:
        """Rouvre la fenêtre sur un entraînement terminé et rejoue la démonstration."""
        self._outcome = outcome
        self._n_sessions = len(outcome.sessions)
        kind = outcome.model.classifier
        self._title.setText(f"Le modèle en action · {CLASSIFIERS.get(kind, kind)}")
        self._subtitle.setText(
            f"{len(outcome.sessions)} sessions · de vraies fenêtres traversent le modèle enregistré"
        )
        self._progress.setVisible(False)
        self._set_step(3)
        self._show_result(outcome)
        self._start_demo()

    def _show_result(self, outcome: TrainingOutcome) -> None:
        loso = outcome.loso
        self._result.setText(
            f"LOSO {_pct(loso.accuracy)}" if loso is not None else "Sans validation"
        )
        self._close_btn.setText("Fermer")

    def _start_demo(self) -> None:
        assert self._outcome is not None
        X = np.vstack([s.X for s in self._outcome.sessions])
        y = np.concatenate([s.y for s in self._outcome.sessions])
        self.animation.set_data(self._outcome.model, X, y)
        self._set_step(3)
        self._status.setText(
            "De vraies fenêtres de vos sessions traversent le modèle final : chaque geste reçoit "
            "une somme pondérée des 16 features, le plus haut score l'emporte."
        )
        self.animation.play()
        self._replay_btn.setEnabled(True)
        self._demo_watch.start()

    def replay(self) -> None:
        """Rejoue la démonstration."""
        if self._outcome is not None:
            self._set_step(3)
            self.animation.play()
            self._demo_watch.start()

    def _check_demo_end(self) -> None:
        if not self.animation.is_playing:
            self._demo_watch.stop()
            self._finished = True
            self._set_step(len(STEPS))
            n, ok = self.animation.n_windows, self.animation.correct
            self._status.setText(
                f"{ok}/{n} fenêtres de la démonstration reconnues. LDA et SVM linéaire sont des "
                "réseaux à une seule couche : simples à recalculer sur l'ESP32."
            )

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs de l'animation."""
        self.animation.apply_palette(palette)

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """Fermer n'arrête que l'animation, jamais l'entraînement."""
        self.animation.stop()
        self._demo_watch.stop()
        super().closeEvent(event)
