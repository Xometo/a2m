"""Tests des réglages enregistrés (sans Qt)."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from a2m.core.config import Config
from a2m.core.settings_store import (
    FIELDS,
    changed_values,
    load_config,
    save_config,
    validate,
    with_value,
)


def test_defaults_are_valid_and_within_bounds() -> None:
    cfg = Config()
    assert validate(cfg) == []
    for spec in FIELDS:
        value = getattr(cfg, spec.name)
        if spec.kind in ("int", "float"):
            assert spec.minimum <= value <= spec.maximum, spec.name
    assert changed_values(cfg) == {}


def test_missing_file_gives_defaults(tmp_path: Path) -> None:
    cfg, warnings = load_config(tmp_path / "absent.json")
    assert cfg == Config() and warnings == []


def test_round_trip_only_changed_values(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    cfg = replace(Config(), window_ms=180.0, protocol_reps=3, protocol_shuffle=True)
    save_config(cfg, path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["settings"] == {"window_ms": 180.0, "protocol_reps": 3, "protocol_shuffle": True}
    loaded, warnings = load_config(path)
    assert warnings == []
    assert (loaded.window_ms, loaded.protocol_reps, loaded.protocol_shuffle) == (180.0, 3, True)
    assert not list(tmp_path.glob("*.tmp"))


def test_invalid_values_are_ignored_with_warning(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    settings = {
        "window_ms": 1000,  # hors bornes
        "protocol_reps": 2.5,  # pas un entier
        "protocol_shuffle": "oui",  # pas un booléen
        "inconnu": 1,
        "notch_freq": 60,  # valide
    }
    path.write_text(json.dumps({"format_version": 1, "settings": settings}), encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg.notch_freq == 60.0
    assert cfg.window_ms == Config().window_ms
    assert cfg.protocol_reps == Config().protocol_reps
    assert len(warnings) == 4


def test_inconsistent_file_falls_back_to_defaults(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(
        json.dumps({"format_version": 1, "settings": {"window_ms": 150, "step_ms": 200}}),
        encoding="utf-8",
    )
    cfg, warnings = load_config(path)
    assert cfg == Config()
    assert any("pas" in w for w in warnings)


@pytest.mark.parametrize("content", ["{pas du json", "[]", '{"settings": 3}'])
def test_unreadable_file(tmp_path: Path, content: str) -> None:
    path = tmp_path / "settings.json"
    path.write_text(content, encoding="utf-8")
    cfg, warnings = load_config(path)
    assert cfg == Config() and len(warnings) == 1


def test_validate_rules() -> None:
    cfg = Config()
    assert validate(replace(cfg, bandpass_low=200, bandpass_high=150))
    assert validate(replace(cfg, bandpass_high=499, fs=500))  # au-dessus de fs/2
    assert validate(replace(cfg, step_ms=220, window_ms=200))
    assert validate(replace(cfg, protocol_gesture_s=0.6))  # ≤ marges 0,75 s
    assert validate(replace(cfg, protocol_countdown_s=4, protocol_rest_s=3))


def test_save_refuses_inconsistent(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        save_config(replace(Config(), step_ms=240, window_ms=200), tmp_path / "s.json")
    assert not (tmp_path / "s.json").exists()


def test_with_value_checks_bounds() -> None:
    assert with_value(Config(), "protocol_reps", 7).protocol_reps == 7
    with pytest.raises(ValueError):
        with_value(Config(), "window_ms", 400)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("BTH98:D3:11:FE:39:8F", "BTH98:D3:11:FE:39:8F"),
        ("  bth98:d3:11:fe:39:8f ", "BTH98:D3:11:FE:39:8F"),
        ("BLE00:07:80:4D:2E:76", "BLE00:07:80:4D:2E:76"),
        ("98:D3:11:FE:39:8F", "BTH98:D3:11:FE:39:8F"),
        ("", ""),
    ],
)
def test_address_accepted_and_normalized(raw: str, expected: str) -> None:
    assert with_value(Config(), "muscle_bit_address", raw).muscle_bit_address == expected


@pytest.mark.parametrize("raw", ["BTH98:D3:11:FE:39", "USB98:D3:11:FE:39:8F", "hub", 12])
def test_address_rejected(raw: object) -> None:
    with pytest.raises(ValueError):
        with_value(Config(), "muscle_bit_address", raw)  # type: ignore[arg-type]
    if isinstance(raw, str):
        assert validate(replace(Config(), muscle_bit_address=raw)) != []


def test_address_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    cfg = with_value(Config(), "muscle_bit_address", "BTH98:D3:11:FE:39:8F")
    save_config(cfg, path)
    loaded, warnings = load_config(path)
    assert warnings == []
    assert loaded.muscle_bit_address == "BTH98:D3:11:FE:39:8F"


def test_invalid_address_in_file_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"settings": {"muscle_bit_address": "n'importe quoi"}}))
    loaded, warnings = load_config(path)
    assert loaded.muscle_bit_address == ""
    assert any("Adresse du hub" in w for w in warnings)
