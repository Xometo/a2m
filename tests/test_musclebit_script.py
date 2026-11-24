"""Tests sans matériel de la logique du script scripts/test_musclebit.py."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "test_musclebit.py"
_spec = importlib.util.spec_from_file_location("musclebit_script", _PATH)
assert _spec is not None and _spec.loader is not None
mb = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = mb  # requis par @dataclass
_spec.loader.exec_module(mb)


def test_find_gaps_continuous() -> None:
    assert mb.find_gaps(range(100, 200)) == []


def test_find_gaps_detects_loss_and_duplicate() -> None:
    gaps = mb.find_gaps([0, 1, 2, 5, 6, 6, 7])
    assert gaps == [mb.Gap(after_seq=2, step=3), mb.Gap(after_seq=6, step=0)]
    assert [g.missing for g in gaps] == [2, 0]


def test_build_report_counts_and_rate() -> None:
    seqs = [0, 1, 2, 5, 6]
    report = mb.build_report(seqs, fs=1000.0, t_first=0.0, t_last=0.004)
    assert report.received == 5
    assert report.expected == 7
    assert report.lost == 2
    assert report.measured_fs == pytest.approx(1000.0)
    assert report.rate_ok and not report.ok


def test_build_report_clean() -> None:
    report = mb.build_report(np.arange(1000), fs=1000.0, t_first=0.0, t_last=0.999)
    assert report.ok


def test_build_dataframe_reference_format() -> None:
    seqs = [10, 11, 13]
    frames = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12)]
    names = ["ch1", "ch2", "ch3", "ch4"]
    df = mb.build_dataframe(seqs, frames, 1000.0, names, "repos", "s1", 0)
    assert list(df.columns) == ["timestamp_s", *names, "label", "session_id", "rep"]
    # Le trou reste visible dans les temps (dérivés de l'index).
    np.testing.assert_allclose(df["timestamp_s"], [0.0, 0.001, 0.003])
    assert df["ch3"].tolist() == [3, 7, 11]


def test_build_dataframe_rejects_wrong_width() -> None:
    with pytest.raises(ValueError):
        mb.build_dataframe([0], [(1, 2)], 1000.0, ["ch1", "ch2", "ch3"], "repos", "s", 0)


def test_ports_to_mask() -> None:
    assert mb.ports_to_mask([1, 2, 3, 4]) == 0x0F
    assert mb.ports_to_mask([2, 4]) == 0b1010
    with pytest.raises(ValueError):
        mb.ports_to_mask([0])
