"""Tests du mapping geste → doigts (lecture/écriture JSON, validation)."""

import json
from pathlib import Path

import pytest

from a2m.core.mapping import (
    FINGERS,
    GestureMapping,
    HandPose,
    default_poses,
    load_mapping,
    save_mapping,
)


def test_defaults_match_specification() -> None:
    m = GestureMapping()
    assert m.pose_for("main_ouverte").flexion == (0.0,) * 5
    assert m.pose_for("main_fermee").flexion == (1.0,) * 5
    pince = m.pose_for("pince").to_dict()
    assert pince["pouce"] == 1.0 and pince["index"] == 1.0
    pointer = m.pose_for("pointer").to_dict()
    assert pointer["index"] == 0.0
    assert all(v == 1.0 for f, v in pointer.items() if f != "index")
    assert set(m.labels) == {"repos", "main_ouverte", "main_fermee", "pince", "pointer"}


@pytest.mark.parametrize(
    "values",
    [
        (0.0, 0.0, 0.0, 0.0),  # 4 doigts
        (0.0, 0.0, 0.0, 0.0, 1.2),
        (0.0, 0.0, 0.0, 0.0, -0.1),
        (0.0, 0.0, 0.0, 0.0, float("nan")),
        (0.0, 0.0, 0.0, 0.0, "1"),
        (0.0, 0.0, 0.0, 0.0, True),
    ],
)
def test_pose_validation(values: tuple) -> None:
    with pytest.raises(ValueError):
        HandPose(values)


def test_pose_helpers() -> None:
    pose = HandPose.uniform(0.5).with_finger("index", 1)
    assert pose.to_dict()["index"] == 1.0
    assert isinstance(pose.flexion[1], float)
    assert HandPose.from_dict(pose.to_dict()) == pose
    with pytest.raises(ValueError):
        HandPose.from_dict({**pose.to_dict(), "sixieme": 0.0})
    with pytest.raises(ValueError):
        pose.with_finger("index", 2.0)


def test_round_trip(tmp_path: Path) -> None:
    m = GestureMapping()
    m.set_pose("pince", HandPose((0.9, 0.8, 0.1, 0.0, 0.0)))
    m.set_pose("nouveau_geste", HandPose.uniform(0.3))
    path = tmp_path / "models" / "mapping.json"
    save_mapping(m, path)
    assert load_mapping(path) == m
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["fingers"] == list(FINGERS)
    assert data["gestures"]["pince"]["pouce"] == 0.9
    assert not list(path.parent.glob("*.tmp"))


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    m = load_mapping(tmp_path / "absent.json", labels=["pince", "autre"])
    assert m.pose_for("pince") == default_poses()["pince"]
    assert "autre" in m.labels and m.pose_for("autre") == HandPose.uniform(0.0)


def test_load_fills_missing_labels(tmp_path: Path) -> None:
    path = tmp_path / "mapping.json"
    partial = GestureMapping({"pince": HandPose.uniform(0.5)})
    save_mapping(partial, path)
    m = load_mapping(path, labels=["repos", "pince"])
    assert m.pose_for("pince") == HandPose.uniform(0.5)
    assert m.pose_for("repos") == default_poses()["repos"]


@pytest.mark.parametrize(
    "content",
    [
        "pas du json",
        "[]",
        json.dumps({"format_version": 99, "fingers": list(FINGERS), "gestures": {}}),
        json.dumps({"format_version": 1, "fingers": ["a"], "gestures": {}}),
        json.dumps({"format_version": 1, "fingers": list(FINGERS)}),
        json.dumps(
            {
                "format_version": 1,
                "fingers": list(FINGERS),
                "gestures": {"pince": {f: 2.0 for f in FINGERS}},
            }
        ),
        json.dumps(
            {"format_version": 1, "fingers": list(FINGERS), "gestures": {"pince": {"pouce": 1}}}
        ),
    ],
)
def test_invalid_files(tmp_path: Path, content: str) -> None:
    path = tmp_path / "mapping.json"
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError):
        load_mapping(path)


def test_reset_and_copy_are_independent() -> None:
    m = GestureMapping()
    c = m.copy()
    c.set_pose("pince", HandPose.uniform(0.5))
    assert m != c
    c.reset("pince")
    assert m == c


def test_make_label() -> None:
    from a2m.core.mapping import make_label

    assert make_label("Pouce levé") == "pouce_levé"
    assert make_label("  Rock'n roll !! ") == "rock_n_roll"
    assert make_label("V de la victoire") == "v_de_la_victoire"
    with pytest.raises(ValueError):
        make_label(" -- ")


def test_gesture_list_adds_custom_gestures() -> None:
    from a2m.core.mapping import gesture_list

    mapping = GestureMapping()
    mapping.set_pose("pouce_levé", HandPose((0.0, 1.0, 1.0, 1.0, 1.0)))
    builtin = ["main_ouverte", "main_fermee", "pince", "pointer"]
    assert gesture_list(builtin, mapping) == [*builtin, "pouce_levé"]
    mapping.remove("pouce_levé")
    mapping.remove("inconnu")  # sans effet
    assert gesture_list(builtin, mapping) == builtin
