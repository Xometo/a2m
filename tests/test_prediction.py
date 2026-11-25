"""Tests de la prédiction en direct (sans Qt ni matériel)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from a2m.core.config import Config
from a2m.core.dsp import StreamingFilter
from a2m.core.features import FeatureExtractor
from a2m.core.mapping import HandPose, step_pose
from a2m.core.ml import load_sessions, session_windows, train_model
from a2m.core.prediction import (
    LivePredictor,
    MajorityVote,
    incompatibility,
    model_filter_config,
)
from tests.test_ml import CHANNELS, write_session

# --------------------------------------------------------------------------
# Vote majoritaire
# --------------------------------------------------------------------------


def test_vote_majority_and_confidence() -> None:
    vote = MajorityVote(5)
    assert vote.current is None
    results = [vote.push(x) for x in ["a", "a", "b", "a", "b", "b", "b"]]
    assert [r[0] for r in results] == ["a", "a", "a", "a", "a", "b", "b"]
    assert results[-1][1] == pytest.approx(4 / 5)
    assert vote.shares(["a", "b", "c"]) == pytest.approx([0.2, 0.8, 0.0])


def test_vote_tie_keeps_previous() -> None:
    vote = MajorityVote(4)
    for x in ["a", "a", "b", "b"]:
        label, share = vote.push(x)
    assert label == "a" and share == 0.5  # égalité : on garde « a »


def test_vote_tie_without_previous_takes_most_recent() -> None:
    vote = MajorityVote(3)
    vote.push("a")
    vote.push("b")  # égalité a/b, « a » déjà retenu
    assert vote.current == "a"
    vote.push("c")  # égalité a/b/c, « a » toujours ex aequo
    assert vote.current == "a"
    vote.push("c")  # fenêtre b, c, c
    assert vote.current == "c"


def test_vote_size_one_is_raw() -> None:
    vote = MajorityVote(1)
    assert [vote.push(x)[0] for x in "abca"] == list("abca")


def test_vote_reset_and_bad_size() -> None:
    vote = MajorityVote(3)
    vote.push("a")
    vote.reset()
    assert vote.current is None and vote.shares(["a"]) == [0.0]
    with pytest.raises(ValueError):
        MajorityVote(0)


# --------------------------------------------------------------------------
# Rampe des doigts
# --------------------------------------------------------------------------


def test_step_pose_limits_speed() -> None:
    open_, closed = HandPose.uniform(0.0), HandPose.uniform(1.0)
    pose = open_
    steps = 0
    while pose != closed:
        pose = step_pose(pose, closed, 0.25)
        steps += 1
        assert steps <= 5
    assert steps == 4  # course complète en 4 pas de 0,25
    assert step_pose(closed, open_, 0.25).flexion == (0.75,) * 5
    assert step_pose(open_, closed, 5.0) == closed
    with pytest.raises(ValueError):
        step_pose(open_, closed, -0.1)


def test_step_pose_never_overshoots() -> None:
    a = HandPose((0.0, 0.3, 0.9, 1.0, 0.5))
    b = HandPose((1.0, 0.3, 0.1, 0.0, 0.55))
    for delta in (0.07, 0.3, 1 / 3):
        pose = a
        for _ in range(50):
            pose = step_pose(pose, b, delta)
        assert pose == b


# --------------------------------------------------------------------------
# Prédicteur
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    tmp = tmp_path_factory.mktemp("pred")
    paths = [write_session(tmp, f"s{i}", seed=i) for i in range(3)]
    cfg = Config()
    model = train_model(load_sessions(paths, cfg), "lda", cfg)
    test_path = write_session(tmp, "test", seed=42)
    return model, test_path


@pytest.mark.parametrize("block", [1, 50, 137])
def test_live_matches_offline(trained, block: int) -> None:  # type: ignore[no-untyped-def]
    """Parité : le flux bloc par bloc donne les décisions brutes du calcul hors ligne."""
    model, path = trained
    df = pd.read_csv(path)
    raw = df[CHANNELS].to_numpy()

    offline = session_windows(path, Config())  # mêmes réglages que le modèle
    predictor = LivePredictor(model, vote_size=1)
    preds = []
    for i in range(0, len(raw), block):
        preds += predictor.push(raw[i : i + block])
    assert len(preds) == offline.windows_total
    # Fenêtres « propres » : mêmes fins que celles gardées hors ligne.
    ends = np.array([p.end_index for p in preds])
    assert np.array_equal(ends, np.arange(199, len(raw), 50))

    filt = StreamingFilter(model_filter_config(model)).process(raw)
    feats, _ = FeatureExtractor(200, 50, 4, model.zc_threshold).push(filt)
    assert [p.raw for p in preds] == model.predict(feats).tolist()
    assert all(p.raw == p.smoothed and p.confidence == 1.0 for p in preds)


def test_live_recognizes_gestures(trained) -> None:  # type: ignore[no-untyped-def]
    model, path = trained
    df = pd.read_csv(path)
    predictor = LivePredictor(model, vote_size=5)
    preds = predictor.push(df[CHANNELS].to_numpy())
    truth = df["label"].to_numpy()
    valid = df["valid"].to_numpy()
    scored = [(p.smoothed, truth[p.end_index]) for p in preds if valid[p.end_index]]
    accuracy = np.mean([a == b for a, b in scored])
    assert accuracy > 0.9


def test_live_uses_model_parameters_not_config(trained) -> None:  # type: ignore[no-untyped-def]
    """Un modèle entraîné à 200 ms garde ses fenêtres même si la configuration a changé."""
    model, _ = trained
    predictor = LivePredictor(replace(model), vote_size=3)
    preds = predictor.push(np.zeros((1000, 4)))
    assert [p.end_index for p in preds] == list(range(199, 1000, 50))


def test_reset_restarts_indices(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    predictor = LivePredictor(model, vote_size=3)
    predictor.push(np.zeros((500, 4)))
    predictor.reset()
    assert predictor.push(np.zeros((200, 4)))[0].end_index == 199
    assert predictor.vote.current is not None


def test_latency_estimate(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    assert LivePredictor(model, vote_size=5).latency_ms() == pytest.approx(100 + 3 * 50)


def test_incompatibility(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    assert incompatibility(model, 1000.0, 4) is None
    assert "voies" in (incompatibility(model, 1000.0, 2) or "")
    assert "Hz" in (incompatibility(model, 500.0, 4) or "")
