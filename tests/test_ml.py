"""Tests de l'entraînement et de la validation par session, sur sessions synthétiques."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from a2m.core.config import Config
from a2m.core.dataset import csv_columns
from a2m.core.features import feature_names
from a2m.core.ml import (
    HISTORY_FILE,
    LinearModel,
    TrainingError,
    active_model_path,
    gesture_estimates,
    load_sessions,
    loso,
    make_classifier,
    read_history,
    save_model,
    session_windows,
    train_model,
)

FS = 1000.0
CHANNELS = ["ch1", "ch2", "ch3", "ch4"]
# Signature de chaque geste : amplitude relative de chaque voie (mV).
SIGNATURES = {
    "repos": [0.02, 0.02, 0.02, 0.02],
    "main_ouverte": [0.4, 0.05, 0.3, 0.05],
    "main_fermee": [0.05, 0.4, 0.05, 0.3],
    "pince": [0.3, 0.3, 0.05, 0.05],
    "pointer": [0.05, 0.05, 0.4, 0.4],
}


def write_session(
    directory: Path,
    session_id: str,
    seed: int,
    gestures: tuple[str, ...] = ("main_ouverte", "main_fermee", "pince", "pointer"),
    reps: int = 2,
    fs: float = FS,
    channels: list[str] = CHANNELS,
) -> Path:
    """Session synthétique au format de référence : repos / geste en alternance.

    Bruit large bande dont l'amplitude par voie dépend du geste, gain par voie
    légèrement différent d'une session à l'autre (repositionnement des électrodes).
    """
    rng = np.random.default_rng(seed)
    gain = rng.uniform(0.8, 1.2, size=len(channels))
    pre, post = int(0.25 * fs), int(0.5 * fs)
    seg_rest, seg_gesture = int(1.5 * fs), int(1.5 * fs)
    labels, reps_col = ["repos"] * seg_rest, [0] * seg_rest
    for rep in range(1, reps + 1):
        for g in gestures:
            labels += [g] * seg_gesture + ["repos"] * seg_rest
            reps_col += [rep] * (seg_gesture + seg_rest)
    labels_arr = np.asarray(labels)
    n = len(labels_arr)
    amp = np.array([SIGNATURES[label][: len(channels)] for label in labels_arr])
    data = rng.normal(size=(n, len(channels))) * amp * gain
    valid = np.ones(n, dtype=int)
    for i in np.flatnonzero(labels_arr[1:] != labels_arr[:-1]) + 1:
        valid[max(0, i - pre) : i + post] = 0

    df = pd.DataFrame(data, columns=channels)
    df.insert(0, "timestamp_s", np.arange(n) / fs)
    df["label"] = labels_arr
    df["session_id"] = session_id
    df["rep"] = reps_col
    df["valid"] = valid
    directory.mkdir(parents=True, exist_ok=True)
    csv = directory / f"{session_id}.csv"
    df[csv_columns(channels)].to_csv(csv, index=False)
    meta = {"session_id": session_id, "fs": fs, "n_channels": len(channels),
            "channel_names": channels, "source": "test"}  # fmt: skip
    csv.with_suffix(".json").write_text(json.dumps(meta), encoding="utf-8")
    return csv


@pytest.fixture
def cfg() -> Config:
    return Config()


@pytest.fixture
def three_sessions(tmp_path: Path) -> list[Path]:
    return [write_session(tmp_path, f"2026112{i}_100000", seed=i) for i in range(3)]


# --------------------------------------------------------------------------
# Fenêtres
# --------------------------------------------------------------------------


def test_session_windows_keeps_only_clean_windows(tmp_path: Path, cfg: Config) -> None:
    sw = session_windows(write_session(tmp_path, "s1", seed=0), cfg)
    df = pd.read_csv(tmp_path / "s1.csv")
    assert sw.X.shape == (sw.n_windows, 16)
    assert 0 < sw.n_windows < sw.windows_total
    assert set(sw.y.tolist()) == set(SIGNATURES)
    # fenêtres gardées = celles sans échantillon invalide et d'une seule étiquette
    ends = np.arange(199, len(df), 50)
    assert sw.windows_total == len(ends)
    kept = sum(
        1
        for end in ends
        if df["valid"].iloc[end - 199 : end + 1].all()
        and df["label"].iloc[end - 199 : end + 1].nunique() == 1
    )
    assert kept == sw.n_windows


def test_session_windows_uses_config_window(tmp_path: Path, cfg: Config) -> None:
    path = write_session(tmp_path, "s1", seed=0)
    a = session_windows(path, cfg)
    b = session_windows(path, replace(cfg, window_ms=150, step_ms=25))
    assert b.windows_total > a.windows_total


def test_incompatible_sessions_rejected(tmp_path: Path, cfg: Config) -> None:
    a = write_session(tmp_path, "a", seed=0)
    b = write_session(tmp_path, "b", seed=1, channels=["ch1", "ch2", "ch3"])
    with pytest.raises(TrainingError, match="Voies"):
        load_sessions([a, b], cfg)
    c = write_session(tmp_path / "c", "c", seed=2, fs=500.0)
    with pytest.raises(TrainingError, match="Fréquences"):
        load_sessions([a, c], replace(cfg, bandpass_high=200))


def test_no_session_rejected(cfg: Config) -> None:
    with pytest.raises(TrainingError):
        load_sessions([], cfg)


# --------------------------------------------------------------------------
# Validation par session
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["lda", "svm"])
def test_loso_learns_signatures(three_sessions: list[Path], cfg: Config, kind: str) -> None:
    sessions = load_sessions(three_sessions, cfg)
    steps: list[int] = []
    result = loso(sessions, kind, cfg, progress=lambda i, n, msg: steps.append(i))
    assert steps == [0, 1, 2]
    assert [f.session_id for f in result.folds] == [s.session_id for s in sessions]
    assert result.classes == sorted(SIGNATURES)
    assert result.n_windows == sum(s.n_windows for s in sessions)  # chaque fenêtre testée 1 fois
    assert result.accuracy > 0.9  # hasard : 0,2
    assert result.balanced_accuracy > 0.9
    assert all(f.unseen_classes == () for f in result.folds)


def test_loso_never_mixes_sessions(three_sessions: list[Path], cfg: Config, monkeypatch) -> None:
    """Le modèle de chaque pli n'est entraîné sur aucune fenêtre de la session de test."""
    sessions = load_sessions(three_sessions, cfg)
    seen: list[int] = []
    original_fit = make_classifier("lda", cfg).__class__.fit

    def spy_fit(self, X, y, **kw):  # type: ignore[no-untyped-def]
        seen.append(len(X))
        return original_fit(self, X, y, **kw)

    monkeypatch.setattr(make_classifier("lda", cfg).__class__, "fit", spy_fit)
    loso(sessions, "lda", cfg)
    total = sum(s.n_windows for s in sessions)
    assert seen == [total - s.n_windows for s in sessions]


def test_loso_needs_two_sessions(three_sessions: list[Path], cfg: Config) -> None:
    with pytest.raises(TrainingError, match="2 sessions"):
        loso(load_sessions(three_sessions[:1], cfg), "lda", cfg)


def test_loso_reports_unseen_classes(tmp_path: Path, cfg: Config) -> None:
    a = write_session(tmp_path, "a", seed=0, gestures=("main_ouverte", "main_fermee"))
    b = write_session(tmp_path, "b", seed=1, gestures=("main_ouverte", "pince"))
    result = loso(load_sessions([a, b], cfg), "lda", cfg)
    assert result.folds[0].unseen_classes == ("main_fermee",)
    assert result.folds[1].unseen_classes == ("pince",)


def test_unknown_classifier(cfg: Config) -> None:
    with pytest.raises(ValueError):
        make_classifier("rf", cfg)


# --------------------------------------------------------------------------
# Modèle exportable
# --------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["lda", "svm"])
def test_linear_model_matches_sklearn(three_sessions: list[Path], cfg: Config, kind: str) -> None:
    """Le modèle autonome (produit matrice-vecteur + argmax) prédit comme scikit-learn."""
    sessions = load_sessions(three_sessions, cfg)
    model = train_model(sessions, kind, cfg)
    X = np.vstack([s.X for s in sessions])
    y = np.concatenate([s.y for s in sessions])
    reference = make_classifier(kind, cfg).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), reference.predict(X))
    assert model.feature_names == feature_names(CHANNELS)
    assert np.asarray(model.coef).shape == (5, 16)
    assert model.window_samples == 200 and model.step_samples == 50


@pytest.mark.parametrize("kind", ["lda", "svm"])
def test_two_class_model_matches_sklearn(tmp_path: Path, cfg: Config, kind: str) -> None:
    paths = [write_session(tmp_path, f"s{i}", i, gestures=("main_fermee",)) for i in range(2)]
    sessions = load_sessions(paths, cfg)
    model = train_model(sessions, kind, cfg)
    X = np.vstack([s.X for s in sessions])
    y = np.concatenate([s.y for s in sessions])
    reference = make_classifier(kind, cfg).fit(X, y)
    assert len(model.classes) == 2 and np.asarray(model.coef).shape == (2, 16)
    np.testing.assert_array_equal(model.predict(X), reference.predict(X))


def test_model_round_trip_and_history(
    three_sessions: list[Path], cfg: Config, tmp_path: Path
) -> None:
    sessions = load_sessions(three_sessions, cfg)
    result = loso(sessions, "lda", cfg)
    models_dir = tmp_path / "models"
    assert active_model_path(models_dir) is None and read_history(models_dir) == []

    first = train_model(sessions, "lda", cfg, result, now=datetime(2026, 11, 25, 10, 0, 0))
    second = train_model(sessions, "svm", cfg, now=datetime(2026, 11, 26, 9, 30, 0))
    save_model(first, models_dir)
    path = save_model(second, models_dir)

    loaded = LinearModel.load(path)
    assert loaded == second
    X = np.vstack([s.X for s in sessions])
    np.testing.assert_array_equal(loaded.predict(X), second.predict(X))

    history = read_history(models_dir)
    assert [h.model_id for h in history] == ["20261125_100000", "20261126_093000"]
    assert history[0].loso_accuracy == pytest.approx(result.accuracy)
    assert history[1].loso_accuracy is None
    assert history[0].date == datetime(2026, 11, 25, 10, 0, 0)
    assert active_model_path(models_dir) == path

    path.unlink()  # modèle actif supprimé : on revient au précédent
    assert active_model_path(models_dir) == models_dir / "model_20261125_100000.json"
    with (models_dir / HISTORY_FILE).open("a", encoding="utf-8") as fh:
        fh.write("ligne illisible\n")
    assert len(read_history(models_dir)) == 2


def test_model_rejects_unknown_version(three_sessions: list[Path], cfg: Config) -> None:
    model = train_model(load_sessions(three_sessions[:1], cfg), "lda", cfg)
    data = model.to_dict()
    data["format_version"] = 99
    with pytest.raises(ValueError):
        LinearModel.from_dict(data)


def test_loso_reports_fold_weights(tmp_path: Path, cfg: Config) -> None:
    """Chaque pli transmet ses poids, alignés sur toutes les classes."""
    a = write_session(tmp_path, "a", seed=0, gestures=("main_ouverte", "main_fermee"))
    b = write_session(tmp_path, "b", seed=1, gestures=("main_ouverte", "pince"))
    c = write_session(tmp_path, "c", seed=2, gestures=("main_ouverte", "pince"))
    seen: list[tuple[int, tuple[int, int], list[str]]] = []
    result = loso(
        load_sessions([a, b, c], cfg),
        "lda",
        cfg,
        on_fold=lambda i, coef, classes: seen.append((i, coef.shape, classes)),
    )
    assert [s[0] for s in seen] == [0, 1, 2]
    assert all(s[1] == (len(result.classes), 16) and s[2] == result.classes for s in seen)


# --------------------------------------------------------------------------
# Estimation par geste
# --------------------------------------------------------------------------


def test_model_keeps_loso_confusion(
    three_sessions: list[Path], cfg: Config, tmp_path: Path
) -> None:
    sessions = load_sessions(three_sessions, cfg)
    result = loso(sessions, "lda", cfg)
    model = train_model(sessions, "lda", cfg, result)
    assert model.loso_classes == result.classes
    assert np.array_equal(model.loso_confusion, result.confusion)
    reloaded = LinearModel.load(model.save(tmp_path / "m"))
    assert reloaded.loso_confusion == model.loso_confusion
    estimates = gesture_estimates(reloaded)
    assert set(estimates) == set(result.classes)
    for i, gesture in enumerate(result.classes):
        row = result.confusion[i]
        assert estimates[gesture].recall == pytest.approx(row[i] / row.sum())
        assert estimates[gesture].n_windows == row.sum()


def test_gesture_estimates_confusion(three_sessions: list[Path], cfg: Config) -> None:
    model = train_model(load_sessions(three_sessions[:1], cfg), "lda", cfg)
    assert model.loso_confusion is None and gesture_estimates(model) == {}
    model = replace(
        model,
        loso_classes=["a", "b", "c"],
        loso_confusion=[[8, 2, 0], [0, 10, 0], [0, 0, 0]],
    )
    est = gesture_estimates(model)
    assert set(est) == {"a", "b"}  # « c » jamais testé
    assert est["a"].recall == pytest.approx(0.8)
    assert est["a"].confused_with == "b" and est["a"].confused_share == pytest.approx(0.2)
    assert est["b"].recall == 1.0 and est["b"].confused_with is None
    assert gesture_estimates(replace(model, loso_confusion=[[1, 0]])) == {}  # forme invalide


def test_old_model_file_without_confusion(
    three_sessions: list[Path], cfg: Config, tmp_path: Path
) -> None:
    model = train_model(load_sessions(three_sessions, cfg), "lda", cfg)
    data = model.to_dict()
    del data["loso_classes"], data["loso_confusion"]  # fichier d'avant l'estimation par geste
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    assert gesture_estimates(LinearModel.load(path)) == {}
