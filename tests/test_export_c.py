"""Tests de l'export C et de la parité Python / C (sans matériel).

Les tests de parité compilent le code C : ils sont sautés si aucun
compilateur (gcc, clang) n'est trouvé.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from a2m.core.config import Config
from a2m.core.export_c import (
    LIBRARY_FILES,
    MODEL_HEADER,
    ExportError,
    _c_float,
    check_model,
    check_parity,
    export_model,
    find_c_compiler,
    reference_chain,
    render_model_header,
)
from a2m.core.ml import load_sessions, session_windows, train_model
from tests.test_ml import CHANNELS, write_session

COMPILER = find_c_compiler()
needs_cc = pytest.mark.skipif(COMPILER is None, reason="aucun compilateur C trouvé")


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory):  # type: ignore[no-untyped-def]
    tmp = tmp_path_factory.mktemp("export")
    paths = [write_session(tmp, f"s{i}", seed=i) for i in range(3)]
    cfg = Config()
    model = train_model(load_sessions(paths, cfg), "lda", cfg)
    test_path = write_session(tmp, "test", seed=7)
    return model, test_path


# --------------------------------------------------------------------------
# Génération du .h
# --------------------------------------------------------------------------


def test_c_float_round_trips() -> None:
    for v in (0.0, 1.0, -3.0, 1e-05, 0.1, 1 / 3, -2.5e300):
        text = _c_float(v)
        assert float(text) == v
        assert any(ch in text for ch in ".e")  # littéral flottant, jamais entier
    with pytest.raises(ExportError):
        _c_float(float("nan"))


def test_header_contains_model(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    text = render_model_header(model)
    defines = dict(re.findall(r"#define (A2M_\w+) (\S+)", text))
    assert defines["A2M_N_CHANNELS"] == "4"
    assert defines["A2M_WINDOW"] == str(model.window_samples)
    assert defines["A2M_STEP"] == str(model.step_samples)
    assert defines["A2M_N_FEATURES"] == str(len(model.feature_names))
    assert defines["A2M_N_CLASSES"] == str(len(model.classes))
    assert defines["A2M_N_SECTIONS"] == "5"  # 4 biquads du passe-bande + notch
    for name in model.classes:
        assert f'"{name}"' in text
    # Les coefficients écrits relisent exactement ceux du modèle.
    coef_block = text.split("A2M_COEF[A2M_N_CLASSES][A2M_N_FEATURES] = {")[1].split("};")[0]
    values = [float(v) for v in re.findall(r"[-+0-9.e]+", coef_block)]
    assert values == [v for row in model.coef for v in row]


def test_header_keeps_accents(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    custom = replace(model, classes=[*model.classes[:-1], "pouce_levé"])
    assert '"pouce_levé"' in render_model_header(custom)


def test_check_model_rejects_inconsistent(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    check_model(model)
    with pytest.raises(ExportError, match="Ordre"):
        check_model(replace(model, feature_names=list(reversed(model.feature_names))))
    with pytest.raises(ExportError):
        check_model(replace(model, intercept=model.intercept[:-1]))
    with pytest.raises(ExportError, match="nul"):
        check_model(replace(model, scale=[0.0] * len(model.scale)))


def test_export_writes_files(trained, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    written = export_model(model, tmp_path / "out")
    assert [p.name for p in written] == [MODEL_HEADER, *LIBRARY_FILES]
    assert all(p.exists() and p.stat().st_size > 0 for p in written)
    assert b"\r\n" not in (tmp_path / "out" / MODEL_HEADER).read_bytes()


def test_reference_chain_matches_training_features(trained) -> None:  # type: ignore[no-untyped-def]
    """La référence Python est bien la chaîne de l'entraînement."""
    model, path = trained
    raw = pd.read_csv(path)[CHANNELS].to_numpy()
    out = reference_chain(model, raw)
    offline = session_windows(path, Config())
    assert len(out.ends) == offline.windows_total
    assert np.array_equal(np.asarray(model.classes)[out.classes], model.predict(out.features))


# --------------------------------------------------------------------------
# Parité (compilation réelle)
# --------------------------------------------------------------------------


@needs_cc
def test_parity_double_is_exact(trained) -> None:  # type: ignore[no-untyped-def]
    model, path = trained
    raw = pd.read_csv(path)[CHANNELS].to_numpy()
    report = check_parity(model, raw, "double", COMPILER)
    assert report.windows_aligned
    assert report.n_windows > 100
    assert report.chain_matches == report.n_windows
    assert report.classify_matches == report.n_vectors
    assert report.feature_error < 1e-9 and report.zc_error == 0
    assert report.passed, report.summary()
    assert report.warnings == ""  # code C propre en -Wall -Wextra -pedantic


@needs_cc
def test_parity_float_like_esp32(trained) -> None:  # type: ignore[no-untyped-def]
    model, path = trained
    raw = pd.read_csv(path)[CHANNELS].to_numpy()
    report = check_parity(model, raw, "float", COMPILER)
    assert report.windows_aligned
    assert report.feature_error < 1e-4  # RMS, MAV, WL
    assert report.zc_error <= 1  # au plus un passage au seuil compté différemment
    assert report.passed, report.summary()
    assert report.warnings == ""


@needs_cc
def test_parity_with_offset_and_odd_length(trained) -> None:  # type: ignore[no-untyped-def]
    """Décalage continu (régime établi au démarrage) et fin hors fenêtre."""
    model, path = trained
    raw = pd.read_csv(path)[CHANNELS].to_numpy()[:1234] + 1.65
    report = check_parity(model, raw, "double", COMPILER)
    assert report.n_windows == (1234 - model.window_samples) // model.step_samples + 1
    assert report.passed, report.summary()


@needs_cc
def test_parity_short_signal_has_no_window(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    report = check_parity(model, np.zeros((50, 4)), "double", COMPILER)
    assert report.n_windows == 0 and report.passed


def test_parity_without_compiler(trained, monkeypatch: pytest.MonkeyPatch) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    monkeypatch.setattr("a2m.core.export_c.find_c_compiler", lambda: None)
    with pytest.raises(ExportError, match="compilateur"):
        check_parity(model, np.zeros((500, 4)))


def test_parity_rejects_wrong_shape(trained) -> None:  # type: ignore[no-untyped-def]
    model, _ = trained
    with pytest.raises(ExportError, match="forme"):
        check_parity(model, np.zeros((500, 3)), compiler="gcc")
