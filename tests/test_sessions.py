"""Tests de la bibliothèque des sessions (sans matériel ni Qt)."""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from a2m.core.config import Config
from a2m.core.dataset import SessionWriter
from a2m.core.protocol import ProtocolPlan, ProtocolRunner, ProtocolSettings
from a2m.core.sessions import (
    channel_stats,
    delete_session,
    label_segments,
    list_sessions,
    load_details,
    read_summary,
    update_notes,
)

FS = 1000.0
NAMES = ["ch1", "ch2", "ch3", "ch4"]


def _record(directory: Path, session_id: str, created_at: str, flat_ch3: bool = False) -> Path:
    settings = ProtocolSettings.from_config(
        Config(), gestures=("main_fermee", "pince"), gesture_s=0.5, rest_s=0.3,
        lead_in_s=0.2, reps=2, transition_pre_s=0.05, transition_post_s=0.1,
    )  # fmt: skip
    runner = ProtocolRunner(ProtocolPlan(settings, FS))
    runner.start()
    rng = np.random.default_rng(0)
    with SessionWriter(directory, session_id, FS, NAMES) as writer:
        while runner.is_running:
            block = rng.standard_normal((50, 4))
            block[:, 3] *= 0.01  # voie 4 faible
            if flat_ch3:
                block[:, 2] = 0.5
            writer.write(block, runner.feed(50))
        return writer.finish(
            {
                "created_at": created_at,
                "source": "Simulée",
                "notes": "ch1 fléchisseurs",
                "protocol": settings.to_dict(),
            }
        )


def test_list_sorted_and_partial_ignored(tmp_path: Path) -> None:
    _record(tmp_path, "s_old", "2026-11-20T10:00:00")
    _record(tmp_path, "s_new", "2026-11-24T09:00:00")
    (tmp_path / "s_wip.csv.partial").write_text("timestamp_s\n", encoding="utf-8")
    sessions = list_sessions(tmp_path)
    assert [s.session_id for s in sessions] == ["s_new", "s_old"]
    s = sessions[0]
    assert s.created_at == datetime(2026, 11, 24, 9, 0, 0)
    assert s.duration_s == pytest.approx(0.2 + 4 * 0.8)
    assert s.gestures == ("main_fermee", "pince") and s.reps == 2
    assert s.source == "Simulée" and s.notes == "ch1 fléchisseurs"
    assert s.metadata_error == ""


def test_missing_directory() -> None:
    assert list_sessions(Path("dossier/inexistant")) == []


def test_missing_or_invalid_metadata(tmp_path: Path) -> None:
    path = _record(tmp_path, "20261124_101500", "2026-11-24T10:15:00")
    path.with_suffix(".json").unlink()
    s = read_summary(path)
    assert s.metadata_error == "métadonnées absentes"
    assert s.created_at == datetime(2026, 11, 24, 10, 15, 0)  # tiré du nom
    path.with_suffix(".json").write_text("[1, 2]", encoding="utf-8")
    assert read_summary(path).metadata_error == "métadonnées invalides"
    path.with_suffix(".json").write_text("{pas du json", encoding="utf-8")
    assert read_summary(path).metadata_error == "métadonnées illisibles"
    # Les détails restent calculables depuis le CSV seul.
    details = load_details(read_summary(path))
    assert details.fs == pytest.approx(FS)


def test_details(tmp_path: Path) -> None:
    details = load_details(read_summary(_record(tmp_path, "s1", "2026-11-24T09:00:00")))
    assert details.n_samples == 3400 and details.duration_s == pytest.approx(3.4)
    by_label = {s.label: s for s in details.labels}
    assert set(by_label) == {"repos", "main_fermee", "pince"}
    assert by_label["main_fermee"].n_reps == 2 and by_label["pince"].n_reps == 2
    assert by_label["main_fermee"].total_s == pytest.approx(1.0)
    assert by_label["main_fermee"].valid_s < by_label["main_fermee"].total_s
    assert 0.6 < details.valid_fraction < 1.0
    assert details.gaps == 0
    assert [s.label for s in details.segments[:3]] == ["repos", "main_fermee", "repos"]
    assert details.segments[1].start_s == pytest.approx(0.2)
    assert details.segments[1].end_s == pytest.approx(0.7)
    weak = {c.name: c.weak for c in details.channels}
    assert weak == {"ch1": False, "ch2": False, "ch3": False, "ch4": True}
    assert details.warnings() == ["ch4 : signal faible"]


def test_flat_channel_and_gap(tmp_path: Path) -> None:
    path = _record(tmp_path, "s2", "2026-11-24T09:00:00", flat_ch3=True)
    df = pd.read_csv(path)
    df.drop(index=range(1000, 1010)).to_csv(path, index=False)  # 10 échantillons perdus
    details = load_details(read_summary(path))
    assert details.gaps == 1
    flat = {c.name: c.flat for c in details.channels}
    assert flat["ch3"] and not flat["ch1"]
    warnings = details.warnings()
    assert any("ch3 : signal plat" in w for w in warnings)
    assert any("trou" in w for w in warnings)


def test_update_notes_and_delete(tmp_path: Path) -> None:
    path = _record(tmp_path, "s3", "2026-11-24T09:00:00")
    s = update_notes(read_summary(path), "  ch2 repositionnée, peau nettoyée  ")
    assert s.notes == "ch2 repositionnée, peau nettoyée"
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["notes"] == s.notes and meta["fs"] == FS  # le reste est conservé
    assert not list(tmp_path.glob("*.tmp"))
    delete_session(s)
    assert not any(tmp_path.iterdir())


def test_label_segments_and_channel_stats() -> None:
    segs = label_segments(["a", "a", "b", "b", "b", "a"], np.arange(6) / 10)
    assert [(s.label, s.start_s, round(s.end_s, 3)) for s in segs] == [
        ("a", 0.0, 0.2),
        ("b", 0.2, 0.5),
        ("a", 0.5, 0.6),
    ]
    assert label_segments([], []) == []
    stats = channel_stats(np.zeros((0, 2)), ["x", "y"])
    assert all(c.flat for c in stats)
