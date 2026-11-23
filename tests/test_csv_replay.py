"""Tests de CsvReplaySource."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from a2m.core.sources.csv_replay import CsvReplaySource


def _make_csv(tmp_path: Path, n: int = 200, fs: float = 100.0, n_channels: int = 4) -> Path:
    """Crée un fichier CSV de session minimal avec JSON voisin."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "timestamp_s": np.arange(n) / fs,
            **{f"ch{i + 1}": rng.standard_normal(n) for i in range(n_channels)},
            "label": "repos",
            "session_id": "test_session",
            "rep": 0,
        }
    )
    csv_path = tmp_path / "session_test.csv"
    df.to_csv(csv_path, index=False)

    meta = {"fs": fs, "source": "test", "date": "2026-01-01"}
    csv_path.with_suffix(".json").write_text(json.dumps(meta))

    return csv_path


def test_shape(tmp_path: Path) -> None:
    path = _make_csv(tmp_path, n=200)
    src = CsvReplaySource(path, replay_speed=1000.0)
    src.start()
    data = src.read(50)
    src.stop()
    assert data.shape == (50, 4)
    assert data.dtype == np.float64


def test_fs_from_json(tmp_path: Path) -> None:
    path = _make_csv(tmp_path, fs=500.0)
    src = CsvReplaySource(path, replay_speed=1000.0)
    assert src.fs == 500.0


def test_fs_from_timestamps(tmp_path: Path) -> None:
    """fs déduit quand le JSON est absent."""
    path = _make_csv(tmp_path, fs=250.0)
    path.with_suffix(".json").unlink()
    src = CsvReplaySource(path, replay_speed=1000.0)
    assert abs(src.fs - 250.0) < 1.0


def test_n_channels(tmp_path: Path) -> None:
    path = _make_csv(tmp_path, n_channels=2)
    src = CsvReplaySource(path, replay_speed=1000.0)
    assert src.n_channels == 2


def test_is_running_lifecycle(tmp_path: Path) -> None:
    path = _make_csv(tmp_path)
    src = CsvReplaySource(path, replay_speed=1000.0)
    assert not src.is_running
    src.start()
    assert src.is_running
    src.stop()
    assert not src.is_running


def test_read_before_start_raises(tmp_path: Path) -> None:
    path = _make_csv(tmp_path)
    src = CsvReplaySource(path, replay_speed=1000.0)
    with pytest.raises(RuntimeError):
        src.read(10)


def test_values_match_csv(tmp_path: Path) -> None:
    """Les données retournées correspondent exactement au CSV."""
    path = _make_csv(tmp_path, n=100)
    df = pd.read_csv(path)
    expected = df[["ch1", "ch2", "ch3", "ch4"]].to_numpy(dtype=np.float64)

    src = CsvReplaySource(path, replay_speed=1000.0)
    src.start()
    data = src.read(100)
    src.stop()

    np.testing.assert_array_equal(data, expected)


def test_stop_iteration_no_loop(tmp_path: Path) -> None:
    """StopIteration levé en fin de fichier sans boucle."""
    path = _make_csv(tmp_path, n=30)
    src = CsvReplaySource(path, replay_speed=1000.0, loop=False)
    src.start()
    src.read(30)
    with pytest.raises(StopIteration):
        src.read(1)
    src.stop()


def test_loop_wraps_around(tmp_path: Path) -> None:
    """Avec loop=True, la lecture continue au-delà de la fin du fichier."""
    path = _make_csv(tmp_path, n=50)
    src = CsvReplaySource(path, replay_speed=1000.0, loop=True)
    src.start()
    data = src.read(80)  # dépasse les 50 échantillons
    src.stop()
    assert data.shape == (80, 4)


def test_loop_data_correctness(tmp_path: Path) -> None:
    """La deuxième boucle renvoie les mêmes données que la première."""
    path = _make_csv(tmp_path, n=40)
    df = pd.read_csv(path)
    expected = df[["ch1", "ch2", "ch3", "ch4"]].to_numpy(dtype=np.float64)

    src = CsvReplaySource(path, replay_speed=1000.0, loop=True)
    src.start()
    first = src.read(40)
    second = src.read(40)
    src.stop()

    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, expected)


def test_no_json_no_timestamp_raises(tmp_path: Path) -> None:
    """Erreur si ni JSON ni timestamp_s ne permettent de déduire fs."""
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame({"ch1": [1.0, 2.0]}).to_csv(csv_path, index=False)
    with pytest.raises(ValueError):
        CsvReplaySource(csv_path)


def test_no_channel_columns_raises(tmp_path: Path) -> None:
    """Erreur si le CSV ne contient aucune colonne de canal."""
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame({"timestamp_s": [0.0, 0.01], "label": ["repos", "repos"]}).to_csv(
        csv_path, index=False
    )
    with pytest.raises(ValueError):
        CsvReplaySource(csv_path)
