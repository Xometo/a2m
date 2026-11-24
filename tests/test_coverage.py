"""Tests de la couverture gestes × sessions (sans Qt)."""

from pathlib import Path

from a2m.core.coverage import compute_coverage, label_reps
from a2m.core.sessions import list_sessions, read_summary
from tests.test_sessions import _record

GESTURES = ("main_fermee", "pince", "pointer")


def test_label_reps_from_protocol_and_csv(tmp_path: Path) -> None:
    path = _record(tmp_path, "s1", "2026-11-24T09:00:00")
    assert label_reps(read_summary(path)) == {"main_fermee": 2, "pince": 2}
    path.with_suffix(".json").unlink()  # sans métadonnées : comptage dans le CSV
    assert label_reps(read_summary(path)) == {"main_fermee": 2, "pince": 2, "repos": 2}


def test_coverage_and_goal(tmp_path: Path) -> None:
    _record(tmp_path, "s1", "2026-11-22T09:00:00")
    _record(tmp_path, "s2", "2026-11-22T15:00:00")
    sessions = list_sessions(tmp_path)
    cov = compute_coverage(sessions, GESTURES, min_sessions=3, min_days=2)
    assert cov.gestures == GESTURES
    assert [s.session_id for s in cov.sessions] == ["s2", "s1"]
    assert cov.counts == ((2, 2), (2, 2), (0, 0))
    assert cov.totals == (4, 4, 0)
    assert len(cov.days) == 1
    assert cov.missing == list(GESTURES)  # 2 sessions < 3 ; pointer jamais enregistré
    assert not cov.ready

    _record(tmp_path, "s3", "2026-11-24T10:00:00")
    cov = compute_coverage(
        list_sessions(tmp_path), ("main_fermee", "pince"), min_sessions=3, min_days=2
    )
    assert len(cov.days) == 2 and cov.missing == [] and cov.ready


def test_unexpected_gesture_added(tmp_path: Path) -> None:
    _record(tmp_path, "s1", "2026-11-24T09:00:00")
    cov = compute_coverage(list_sessions(tmp_path), ("pince",), min_sessions=1, min_days=1)
    assert cov.gestures == ("pince", "main_fermee")


def test_empty() -> None:
    cov = compute_coverage([], GESTURES, min_sessions=3, min_days=2)
    assert cov.sessions == () and cov.totals == (0, 0, 0) and not cov.ready
