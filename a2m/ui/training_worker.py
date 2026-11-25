"""Thread d'entraînement : lecture des sessions, validation LOSO, modèle final."""

from dataclasses import dataclass
from pathlib import Path

from PyQt6.QtCore import QThread, pyqtSignal

from a2m.core.config import Config
from a2m.core.features import feature_names
from a2m.core.ml import LinearModel, LosoResult, SessionWindows, load_sessions, loso, train_model


@dataclass
class TrainingOutcome:
    """Résultat d'un entraînement (le modèle n'est pas encore enregistré)."""

    sessions: list[SessionWindows]
    loso: LosoResult | None  # None avec une seule session : pas de validation possible
    model: LinearModel


class TrainingWorker(QThread):
    """Entraîne hors du thread principal : l'interface reste réactive.

    Progression en 2n + 1 étapes : lecture des n sessions, n plis de
    validation, modèle final. Avec une seule session (essais), pas de
    validation : le modèle est entraîné directement, sans précision LOSO.
    """

    progress = pyqtSignal(int, int, str)  # étape, total, message
    fold_weights = pyqtSignal(object, object, object)  # coef (K, F), classes, noms des features
    succeeded = pyqtSignal(object)  # TrainingOutcome
    failed = pyqtSignal(str)

    def __init__(self, csv_paths: list[Path], classifier: str, config: Config) -> None:
        super().__init__()
        self._paths = list(csv_paths)
        self._kind = classifier
        self._cfg = config

    def run(self) -> None:
        """Enchaîne les étapes ; toute erreur est émise par `failed`."""
        n = len(self._paths)
        folds = n if n >= 2 else 0
        total = n + folds + 1
        try:
            sessions = load_sessions(
                self._paths, self._cfg, lambda i, _n, msg: self.progress.emit(i, total, msg)
            )
            result = None
            names = feature_names(sessions[0].channel_names)
            if folds:
                result = loso(
                    sessions,
                    self._kind,
                    self._cfg,
                    lambda i, _n, msg: self.progress.emit(n + i, total, msg),
                    lambda _i, coef, classes: self.fold_weights.emit(coef, classes, names),
                )
            self.progress.emit(
                n + folds, total, "Entraînement du modèle final sur toutes les sessions"
            )
            model = train_model(sessions, self._kind, self._cfg, result)
        except Exception as exc:  # message affiché tel quel à l'utilisateur
            self.failed.emit(str(exc))
            return
        self.progress.emit(total, total, "Terminé")
        self.succeeded.emit(TrainingOutcome(sessions, result, model))
