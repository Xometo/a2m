"""Entraînement et validation par session (leave-one-session-out), sans Qt.

Chaîne, identique à celle de la prédiction en direct :

    CSV brut → StreamingFilter (causal) → FeatureExtractor → standardisation → LDA / SVM linéaire

Une fenêtre n'est gardée pour l'entraînement que si tous ses échantillons
sont valides (`valid = 1`) et portent la même étiquette : les fenêtres à
cheval sur un changement de consigne sont écartées.

Le modèle final est un `LinearModel` : coefficients, intercepts, moyenne et
écart-type de standardisation, ordre des features, classes, paramètres de
fenêtrage et de filtrage. Il est enregistré en JSON (pas de pickle) : c'est
ce que l'export C relira. Sa prédiction est un simple produit matrice-vecteur
suivi d'un argmax, recalculable à l'identique sur l'ESP32.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from a2m.core.config import Config
from a2m.core.dataset import read_session
from a2m.core.dsp import StreamingFilter
from a2m.core.features import FeatureExtractor, feature_names, window_samples

MODEL_FORMAT_VERSION = 1
HISTORY_FILE = "history.jsonl"
MODEL_PREFIX = "model_"

CLASSIFIERS: dict[str, str] = {"lda": "LDA", "svm": "SVM linéaire"}

Progress = Callable[[int, int, str], None]  # (étape, total, message)
FoldCallback = Callable[[int, "npt.NDArray[np.float64]", list[str]], None]  # pli, coef, classes


class TrainingError(ValueError):
    """Données insuffisantes ou incompatibles, avec un message destiné à l'utilisateur."""


# --------------------------------------------------------------------------
# Jeu de données
# --------------------------------------------------------------------------


@dataclass
class SessionWindows:
    """Fenêtres étiquetées d'une session."""

    session_id: str
    fs: float
    channel_names: list[str]
    X: npt.NDArray[np.float64] = field(repr=False)  # (k, n_features)
    y: npt.NDArray[np.str_] = field(repr=False)  # (k,)
    windows_total: int  # fenêtres produites, y compris celles écartées

    @property
    def n_windows(self) -> int:
        """Fenêtres gardées pour l'entraînement."""
        return len(self.y)


def session_windows(csv_path: Path, cfg: Config) -> SessionWindows:
    """Filtre une session, la découpe en fenêtres et garde les fenêtres propres.

    La fréquence et les voies sont celles de la session (JSON, sinon CSV).
    """
    df, meta = read_session(csv_path)
    columns = list(df.columns)
    if "label" not in columns or "valid" not in columns:
        raise TrainingError(f"{Path(csv_path).name} : colonnes label/valid absentes.")
    names = meta.get("channel_names") or columns[1 : columns.index("label")]
    names = [str(n) for n in names]
    fs = float(meta.get("fs") or cfg.fs)
    session_id = str(meta.get("session_id") or Path(csv_path).stem)

    raw = df[names].to_numpy(dtype=np.float64)
    try:
        filt = StreamingFilter(replace(cfg, fs=fs, n_channels=len(names))).process(raw)
    except ValueError as exc:
        raise TrainingError(f"Session {session_id} : filtre impossible ({exc}).") from exc

    win = window_samples(cfg.window_ms, fs)
    step = window_samples(cfg.step_ms, fs)
    extractor = FeatureExtractor(win, step, len(names), cfg.zc_threshold_mv)
    X, ends = extractor.push(filt)

    labels = df["label"].astype(str).to_numpy()
    valid = df["valid"].to_numpy(dtype=np.int64)
    # Sommes cumulées : invalides et changements d'étiquette dans [début, fin].
    invalid_cum = np.concatenate([[0], np.cumsum(valid == 0)])
    change = np.concatenate([[0], labels[1:] != labels[:-1]])
    change_cum = np.cumsum(change)
    starts = ends - win + 1
    clean = (invalid_cum[ends + 1] - invalid_cum[starts] == 0) & (
        change_cum[ends] - change_cum[starts] == 0
    )
    return SessionWindows(
        session_id=session_id,
        fs=fs,
        channel_names=names,
        X=X[clean],
        y=labels[ends[clean]],
        windows_total=len(ends),
    )


def load_sessions(
    csv_paths: Sequence[Path], cfg: Config, progress: Progress | None = None
) -> list[SessionWindows]:
    """Fenêtres de plusieurs sessions ; vérifie qu'elles sont compatibles entre elles."""
    out: list[SessionWindows] = []
    for i, path in enumerate(csv_paths):
        if progress:
            progress(i, len(csv_paths), f"Lecture de {Path(path).stem}")
        out.append(session_windows(Path(path), cfg))
    check_compatible(out)
    return out


def check_compatible(sessions: Sequence[SessionWindows]) -> None:
    """Lève TrainingError si les sessions diffèrent en fréquence ou en voies, ou sont vides."""
    if not sessions:
        raise TrainingError("Aucune session sélectionnée.")
    ref = sessions[0]
    for s in sessions:
        if s.fs != ref.fs:
            raise TrainingError(
                f"Fréquences différentes : {ref.session_id} à {ref.fs:g} Hz, "
                f"{s.session_id} à {s.fs:g} Hz."
            )
        if s.channel_names != ref.channel_names:
            raise TrainingError(
                f"Voies différentes : {ref.session_id} {ref.channel_names}, "
                f"{s.session_id} {s.channel_names}."
            )
        if s.n_windows == 0:
            raise TrainingError(f"Session {s.session_id} : aucune fenêtre exploitable.")


# --------------------------------------------------------------------------
# Classifieurs
# --------------------------------------------------------------------------


def make_classifier(kind: str, cfg: Config) -> Pipeline:
    """Standardisation suivie d'un classifieur linéaire (LDA ou SVM linéaire)."""
    if kind == "lda":
        clf: Any = LinearDiscriminantAnalysis(solver="svd")
    elif kind == "svm":
        clf = LinearSVC(C=cfg.svm_c, dual="auto", max_iter=20000)
    else:
        raise ValueError(f"Classifieur inconnu : {kind!r} (lda ou svm)")
    return make_pipeline(StandardScaler(), clf)


def _stack(sessions: Sequence[SessionWindows]) -> tuple[npt.NDArray[np.float64], npt.NDArray]:
    return np.vstack([s.X for s in sessions]), np.concatenate([s.y for s in sessions])


# --------------------------------------------------------------------------
# Validation par session
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldResult:
    """Résultat d'une session tenue à l'écart (test)."""

    session_id: str
    n_windows: int
    accuracy: float
    balanced_accuracy: float
    unseen_classes: tuple[str, ...]  # classes du test absentes de l'entraînement


@dataclass
class LosoResult:
    """Validation leave-one-session-out complète."""

    classifier: str
    classes: list[str]
    folds: list[FoldResult]
    confusion: npt.NDArray[np.int64] = field(repr=False)  # [vraie, prédite], toutes sessions

    @property
    def n_windows(self) -> int:
        """Fenêtres testées (chacune une seule fois)."""
        return int(self.confusion.sum())

    @property
    def accuracy(self) -> float:
        """Précision sur toutes les fenêtres testées."""
        total = self.confusion.sum()
        return float(np.trace(self.confusion) / total) if total else 0.0

    @property
    def balanced_accuracy(self) -> float:
        """Moyenne des rappels par classe (insensible au déséquilibre repos / gestes)."""
        support = self.confusion.sum(axis=1)
        recalls = np.diag(self.confusion)[support > 0] / support[support > 0]
        return float(recalls.mean()) if len(recalls) else 0.0

    @property
    def mean_session_accuracy(self) -> float:
        """Moyenne des précisions par session."""
        return float(np.mean([f.accuracy for f in self.folds])) if self.folds else 0.0

    @property
    def worst_fold(self) -> FoldResult | None:
        """Session la moins bien reconnue."""
        return min(self.folds, key=lambda f: f.accuracy) if self.folds else None


def balanced_accuracy(y_true: npt.ArrayLike, y_pred: npt.ArrayLike) -> float:
    """Moyenne des rappels sur les classes présentes dans `y_true`."""
    t, p = np.asarray(y_true), np.asarray(y_pred)
    recalls = [float(np.mean(p[t == c] == c)) for c in np.unique(t)]
    return float(np.mean(recalls)) if recalls else 0.0


def loso(
    sessions: Sequence[SessionWindows],
    kind: str,
    cfg: Config,
    progress: Progress | None = None,
    on_fold: FoldCallback | None = None,
) -> LosoResult:
    """Validation par session : chaque session sert une fois de test, les autres d'entraînement.

    Les fenêtres d'une même session ne sont jamais réparties entre
    entraînement et test. `on_fold(i, coef, classes)` reçoit les poids de
    chaque modèle intermédiaire, alignés sur toutes les classes (zéros pour
    une classe absente de l'entraînement du pli).
    """
    check_compatible(sessions)
    if len(sessions) < 2:
        raise TrainingError("Il faut au moins 2 sessions pour une validation par session.")
    _, y_all = _stack(sessions)
    classes = sorted(set(y_all.tolist()))
    confusion = np.zeros((len(classes), len(classes)), dtype=np.int64)
    folds: list[FoldResult] = []
    for i, test in enumerate(sessions):
        if progress:
            progress(i, len(sessions), f"Validation : session {test.session_id} en test")
        train = [s for s in sessions if s is not test]
        X_train, y_train = _stack(train)
        if len(set(y_train.tolist())) < 2:
            raise TrainingError("Les sessions d'entraînement ne contiennent qu'une seule classe.")
        model = make_classifier(kind, cfg).fit(X_train, y_train)
        if on_fold is not None:
            coef, _, fold_classes = _linear_parts(model)
            aligned = np.zeros((len(classes), coef.shape[1]))
            for row, c in zip(coef, fold_classes, strict=True):
                aligned[classes.index(c)] = row
            on_fold(i, aligned, classes)
        y_pred = model.predict(test.X)
        confusion += confusion_matrix(test.y, y_pred, labels=classes)
        folds.append(
            FoldResult(
                session_id=test.session_id,
                n_windows=test.n_windows,
                accuracy=float(np.mean(y_pred == test.y)),
                balanced_accuracy=balanced_accuracy(test.y, y_pred),
                unseen_classes=tuple(sorted(set(test.y.tolist()) - set(y_train.tolist()))),
            )
        )
    return LosoResult(kind, classes, folds, confusion)


# --------------------------------------------------------------------------
# Modèle linéaire exportable
# --------------------------------------------------------------------------


@dataclass
class LinearModel:
    """Modèle linéaire autonome : tout ce qu'il faut pour prédire, ici ou en C.

    score_k = Σ_j coef[k, j] × (x_j − mean_j) / scale_j + intercept_k ;
    classe prédite = classes[argmax_k score_k].
    """

    model_id: str
    trained_at: str  # ISO 8601
    classifier: str
    classes: list[str]
    feature_names: list[str]
    channel_names: list[str]
    mean: list[float]
    scale: list[float]
    coef: list[list[float]]  # (n_classes, n_features)
    intercept: list[float]
    fs: float
    window_ms: float
    step_ms: float
    window_samples: int
    step_samples: int
    zc_threshold: float
    filter: dict[str, float]  # passe-bande et coupe-bande utilisés pour les features
    sessions: list[str]  # sessions d'entraînement
    n_windows: int
    loso_accuracy: float | None = None
    loso_balanced_accuracy: float | None = None
    # Matrice de confusion LOSO [vraie, prédite], dans l'ordre de `loso_classes`
    # (absente des modèles antérieurs et sans validation).
    loso_classes: list[str] | None = None
    loso_confusion: list[list[int]] | None = None
    format_version: int = MODEL_FORMAT_VERSION

    # ---- prédiction -------------------------------------------------------

    def decision_function(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Scores (n, n_classes) des fenêtres X (n, n_features)."""
        x = np.atleast_2d(np.asarray(X, dtype=np.float64))
        z = (x - np.asarray(self.mean)) / np.asarray(self.scale)
        return z @ np.asarray(self.coef).T + np.asarray(self.intercept)

    def predict(self, X: npt.ArrayLike) -> npt.NDArray[np.str_]:
        """Classe prédite pour chaque fenêtre."""
        return np.asarray(self.classes)[np.argmax(self.decision_function(X), axis=1)]

    # ---- fichiers ---------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Dictionnaire sérialisable en JSON."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LinearModel:
        """Relit un modèle enregistré."""
        version = data.get("format_version")
        if version != MODEL_FORMAT_VERSION:
            raise ValueError(f"Version de modèle non prise en charge : {version}")
        return cls(**data)

    def save(self, directory: Path) -> Path:
        """Écrit `model_<id>.json` dans `directory` (écriture atomique) et renvoie son chemin."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{MODEL_PREFIX}{self.model_id}.json"
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> LinearModel:
        """Lit un modèle depuis son fichier JSON."""
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def _linear_parts(
    pipeline: Pipeline,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], list[str]]:
    """Coefficients (K, F), intercepts (K,) et classes d'un pipeline entraîné.

    À deux classes, scikit-learn ne garde qu'une ligne w (score > 0 → classe 1) ;
    on la dédouble en (−w, w) pour garder la même règle argmax qu'à K classes.
    """
    clf = pipeline[-1]
    coef = np.asarray(clf.coef_, dtype=np.float64)
    intercept = np.atleast_1d(np.asarray(clf.intercept_, dtype=np.float64))
    classes = [str(c) for c in clf.classes_]
    if len(classes) == 2 and coef.shape[0] == 1:
        coef = np.vstack([-coef, coef])
        intercept = np.concatenate([-intercept, intercept])
    return coef, intercept, classes


def train_model(
    sessions: Sequence[SessionWindows],
    kind: str,
    cfg: Config,
    loso_result: LosoResult | None = None,
    now: datetime | None = None,
) -> LinearModel:
    """Entraîne le modèle final sur toutes les sessions et le rend autonome."""
    check_compatible(sessions)
    X, y = _stack(sessions)
    if len(set(y.tolist())) < 2:
        raise TrainingError("Il faut au moins deux classes pour entraîner un classifieur.")
    pipeline = make_classifier(kind, cfg).fit(X, y)
    scaler = pipeline[0]
    coef, intercept, classes = _linear_parts(pipeline)
    ref = sessions[0]
    now = now or datetime.now()
    return LinearModel(
        model_id=now.strftime("%Y%m%d_%H%M%S"),
        trained_at=now.isoformat(timespec="seconds"),
        classifier=kind,
        classes=classes,
        feature_names=feature_names(ref.channel_names),
        channel_names=list(ref.channel_names),
        mean=scaler.mean_.tolist(),
        scale=scaler.scale_.tolist(),
        coef=coef.tolist(),
        intercept=intercept.tolist(),
        fs=ref.fs,
        window_ms=cfg.window_ms,
        step_ms=cfg.step_ms,
        window_samples=window_samples(cfg.window_ms, ref.fs),
        step_samples=window_samples(cfg.step_ms, ref.fs),
        zc_threshold=cfg.zc_threshold_mv,
        filter={
            "bandpass_low": cfg.bandpass_low,
            "bandpass_high": cfg.bandpass_high,
            "bandpass_order": cfg.bandpass_order,
            "notch_freq": cfg.notch_freq,
            "notch_q": cfg.notch_q,
        },
        sessions=[s.session_id for s in sessions],
        n_windows=len(y),
        loso_accuracy=loso_result.accuracy if loso_result else None,
        loso_balanced_accuracy=loso_result.balanced_accuracy if loso_result else None,
        loso_classes=list(loso_result.classes) if loso_result else None,
        loso_confusion=loso_result.confusion.tolist() if loso_result else None,
    )


@dataclass(frozen=True)
class GestureEstimate:
    """Précision attendue d'un geste sur une nouvelle session (validation par session)."""

    gesture: str
    recall: float  # part des fenêtres du geste bien reconnues, sessions jamais vues
    n_windows: int  # fenêtres du geste testées
    confused_with: str | None  # geste le plus souvent prédit à sa place
    confused_share: float  # part des fenêtres du geste prises pour `confused_with`


def gesture_estimates(model: LinearModel) -> dict[str, GestureEstimate]:
    """Estimation par geste tirée de la confusion LOSO du modèle ({} si elle manque)."""
    if not model.loso_classes or model.loso_confusion is None:
        return {}
    return estimates_from_confusion(model.loso_classes, model.loso_confusion)


def estimates_from_confusion(
    classes: Sequence[str], confusion: npt.ArrayLike
) -> dict[str, GestureEstimate]:
    """Estimation par geste d'une matrice de confusion LOSO [vraie, prédite]."""
    classes = list(classes)
    confusion = np.asarray(confusion, dtype=np.int64)
    if confusion.shape != (len(classes), len(classes)):
        return {}
    out: dict[str, GestureEstimate] = {}
    for i, gesture in enumerate(classes):
        row = confusion[i]
        support = int(row.sum())
        if support == 0:
            continue
        errors = row.copy()
        errors[i] = 0
        j = int(np.argmax(errors))
        out[gesture] = GestureEstimate(
            gesture,
            float(row[i] / support),
            support,
            classes[j] if errors[j] > 0 else None,
            float(errors[j] / support),
        )
    return out


# --------------------------------------------------------------------------
# Historique des modèles
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class HistoryEntry:
    """Une version de modèle enregistrée, pour suivre la précision dans le temps."""

    model_id: str
    trained_at: str
    classifier: str
    sessions: tuple[str, ...]
    n_windows: int
    loso_accuracy: float | None
    loso_balanced_accuracy: float | None

    @property
    def date(self) -> datetime | None:
        """Date d'entraînement."""
        try:
            return datetime.fromisoformat(self.trained_at)
        except ValueError:
            return None

    @classmethod
    def from_model(cls, model: LinearModel) -> HistoryEntry:
        """Entrée d'historique d'un modèle."""
        return cls(
            model.model_id,
            model.trained_at,
            model.classifier,
            tuple(model.sessions),
            model.n_windows,
            model.loso_accuracy,
            model.loso_balanced_accuracy,
        )


def save_model(model: LinearModel, directory: Path) -> Path:
    """Enregistre le modèle et l'ajoute à l'historique ; il devient le modèle actif."""
    path = model.save(directory)
    entry = asdict(HistoryEntry.from_model(model))
    entry["sessions"] = list(entry["sessions"])
    with (Path(directory) / HISTORY_FILE).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return path


def read_history(directory: Path) -> list[HistoryEntry]:
    """Versions enregistrées, de la plus ancienne à la plus récente (lignes illisibles ignorées)."""
    path = Path(directory) / HISTORY_FILE
    if not path.exists():
        return []
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            data = json.loads(line)
            data["sessions"] = tuple(data.get("sessions", ()))
            entries.append(HistoryEntry(**data))
        except (json.JSONDecodeError, TypeError):
            continue
    return entries


def active_model_path(directory: Path) -> Path | None:
    """Fichier du modèle actif : la dernière version enregistrée encore présente."""
    for entry in reversed(read_history(directory)):
        path = Path(directory) / f"{MODEL_PREFIX}{entry.model_id}.json"
        if path.exists():
            return path
    return None
