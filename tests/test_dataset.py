"""Tests de l'écriture et de la lecture des sessions (sans matériel)."""

from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from a2m.core.config import Config
from a2m.core.dataset import SessionWriter, csv_columns, new_session_id, read_session
from a2m.core.protocol import ProtocolPlan, ProtocolRunner, ProtocolSettings
from a2m.core.sources.csv_replay import CsvReplaySource

FS = 1000.0
NAMES = ["ch1", "ch2", "ch3", "ch4"]


def _plan() -> ProtocolPlan:
    settings = ProtocolSettings.from_config(
        Config(), gestures=("main_fermee", "pince"), gesture_s=0.4, rest_s=0.3,
        lead_in_s=0.2, reps=1, transition_pre_s=0.05, transition_post_s=0.1,
    )  # fmt: skip
    return ProtocolPlan(settings, FS)


def _record(tmp_path: Path, session_id: str = "s1") -> tuple[Path, np.ndarray]:
    """Enregistre une séance complète à partir de blocs aléatoires de 50 échantillons."""
    plan = _plan()
    runner = ProtocolRunner(plan)
    runner.start()
    rng = np.random.default_rng(1)
    chunks = []
    with SessionWriter(tmp_path, session_id, FS, NAMES) as writer:
        while runner.is_running:
            block = rng.standard_normal((50, 4)) * 1e3
            ann = runner.feed(len(block))
            writer.write(block, ann)
            chunks.append(block[: len(ann)])
        path = writer.finish({"source": "Simulée", "notes": "ch1 fléchisseurs, câble au coude"})
    return path, np.concatenate(chunks)


def test_session_id_format() -> None:
    assert new_session_id(datetime(2026, 11, 24, 15, 30, 12)) == "20261124_153012"


def test_round_trip(tmp_path: Path) -> None:
    path, data = _record(tmp_path)
    df, meta = read_session(path)
    plan = _plan()

    assert list(df.columns) == csv_columns(NAMES)
    assert len(df) == plan.total_samples == len(data)
    np.testing.assert_allclose(df["timestamp_s"], np.arange(len(df)) / FS, atol=1e-9)
    np.testing.assert_allclose(df[NAMES].to_numpy(), data, rtol=1e-6, atol=1e-9)
    expected = plan.annotate(0, plan.total_samples)
    assert df["label"].tolist() == list(expected.labels)
    assert df["rep"].tolist() == expected.reps.tolist()
    assert df["valid"].tolist() == expected.valid.tolist()
    assert set(df["session_id"]) == {"s1"}

    assert meta["fs"] == FS
    assert meta["n_samples"] == len(df)
    assert meta["channel_names"] == NAMES
    assert meta["notes"] == "ch1 fléchisseurs, câble au coude"  # accents en UTF-8
    assert not list(tmp_path.glob("*.partial"))


def test_csv_replay_reads_recorded_session(tmp_path: Path) -> None:
    """Une session enregistrée se rejoue (fs lu dans le JSON, colonne valid ignorée)."""
    path, data = _record(tmp_path)
    source = CsvReplaySource(path, replay_speed=1000.0, loop=False)
    assert source.fs == FS and source.n_channels == 4


def test_abort_removes_partial(tmp_path: Path) -> None:
    plan = _plan()
    runner = ProtocolRunner(plan)
    runner.start()
    writer = SessionWriter(tmp_path, "s2", FS, NAMES)
    writer.write(np.zeros((50, 4)), runner.feed(50))
    assert list(tmp_path.glob("*.partial"))
    writer.abort()
    assert not any(tmp_path.iterdir())
    with pytest.raises(RuntimeError):
        writer.write(np.zeros((50, 4)), runner.feed(50))


def test_context_manager_aborts_on_error(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        with SessionWriter(tmp_path, "s3", FS, NAMES):
            raise KeyError("boom")
    assert not any(tmp_path.iterdir())


def test_refuses_existing_session(tmp_path: Path) -> None:
    _record(tmp_path, "dup")
    with pytest.raises(FileExistsError):
        SessionWriter(tmp_path, "dup", FS, NAMES)


def test_rejects_discontinuity_and_bad_shape(tmp_path: Path) -> None:
    plan = _plan()
    runner = ProtocolRunner(plan)
    runner.start()
    with SessionWriter(tmp_path, "s4", FS, NAMES) as writer:
        first = runner.feed(10)
        with pytest.raises(ValueError):
            writer.write(np.zeros((10, 3)), first)
        writer.write(np.zeros((10, 4)), first)
        runner.feed(10)  # bloc sauté
        with pytest.raises(ValueError):
            writer.write(np.zeros((10, 4)), runner.feed(10))
