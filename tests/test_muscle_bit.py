"""Tests de MuscleBitSource, sans matériel : module `plux` factice."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from a2m.core.sources.muscle_bit import (
    BIOSIGNALSPLUX_EMG,
    BITALINO_EMG,
    FrameAssembler,
    MuscleBitError,
    MuscleBitSource,
    load_plux,
    ports_to_mask,
    transfer_for,
)

ADDRESS = "BTH00:07:80:00:00:01"


def make_fake_plux(
    frames: list[tuple[int, list[int]]],
    devices: list[tuple[str, str]] | None = None,
    description: str = "BITalino",
    fail_connect: bool = False,
) -> ModuleType:
    """Module factice imitant l'API à rappels de PLUX.

    `loop()` envoie les trames de `frames` une à une jusqu'à ce que
    `onRawFrame` renvoie True ; une fois la liste épuisée, il appelle
    `onTimeout` (appareil muet).
    """
    feed: Iterator[tuple[int, list[int]]] = iter(frames)
    log: dict[str, Any] = {"started": None, "stopped": False, "closed": False}

    class SignalsDev:
        def __init__(self, address: str) -> None:
            if fail_connect:
                raise RuntimeError("Device not found")
            log["address"] = address

        def getProperties(self) -> dict[str, Any]:  # noqa: N802
            return {"description": description, "fwVersion": 1282}

        def setTimeout(self, ms: int) -> None:  # noqa: N802
            log["timeout_ms"] = ms

        def start(self, fs: float, mask: int, bits: int) -> None:
            log["started"] = (fs, mask, bits)

        def loop(self) -> None:
            for seq, data in feed:
                if self.onRawFrame(seq, data):  # type: ignore[attr-defined]
                    return
            self.onTimeout()  # type: ignore[attr-defined]

        def stop(self) -> None:
            log["stopped"] = True

        def close(self) -> None:
            log["closed"] = True

    class BaseDev:
        @staticmethod
        def findDevices() -> list[tuple[str, str]]:  # noqa: N802
            return devices if devices is not None else [(ADDRESS, "MuscleBIT")]

    module = ModuleType("plux")
    module.SignalsDev = SignalsDev  # type: ignore[attr-defined]
    module.BaseDev = BaseDev  # type: ignore[attr-defined]
    module.log = log  # type: ignore[attr-defined]
    return module


def frames_from(seqs: list[int], n_channels: int = 4) -> list[tuple[int, list[int]]]:
    """Trames dont chaque voie vaut l'index × 10 + numéro de voie."""
    return [(s, [s * 10 + c for c in range(n_channels)]) for s in seqs]


def make_source(plux: ModuleType, **kwargs: Any) -> MuscleBitSource:
    return MuscleBitSource(address=kwargs.pop("address", ADDRESS), plux_module=plux, **kwargs)


# --------------------------------------------------------------------------
# Conversion et utilitaires
# --------------------------------------------------------------------------


def test_bitalino_transfer_midscale_is_zero() -> None:
    assert BITALINO_EMG.to_mv([512])[0] == pytest.approx(0.0)


def test_bitalino_transfer_range() -> None:
    # ±1,64 mV environ sur la pleine échelle (fiche technique BITalino EMG)
    low, high = BITALINO_EMG.to_mv([0, BITALINO_EMG.adc_max])
    assert low == pytest.approx(-1.635, abs=0.01)
    assert high == pytest.approx(1.632, abs=0.01)


def test_transfer_for_description() -> None:
    assert transfer_for({"description": "BITalino"}) is BITALINO_EMG
    assert transfer_for({"description": "biosignalsplux"}) is BIOSIGNALSPLUX_EMG
    assert transfer_for({}) is BIOSIGNALSPLUX_EMG


def test_ports_to_mask() -> None:
    assert ports_to_mask([1, 2, 3, 4]) == 0b1111
    assert ports_to_mask([2, 5]) == 0b10010
    with pytest.raises(ValueError):
        ports_to_mask([0])
    with pytest.raises(ValueError):
        ports_to_mask([17])


def test_load_plux_missing_gives_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PLUX_DIR", raising=False)
    monkeypatch.setitem(sys.modules, "plux", None)  # import plux → ImportError
    with pytest.raises(MuscleBitError, match="plux.pyd"):
        load_plux(tmp_path)


# --------------------------------------------------------------------------
# FrameAssembler
# --------------------------------------------------------------------------


def test_assembler_in_order() -> None:
    asm = FrameAssembler(2)
    for seq in range(5):
        asm.push(seq, [seq, -seq])
    out = asm.take(5)
    assert out.shape == (5, 2)
    np.testing.assert_array_equal(out[:, 0], np.arange(5))
    assert asm.lost == 0 and asm.available == 0


def test_assembler_fills_gap_with_last_frame() -> None:
    asm = FrameAssembler(1)
    asm.push(0, [7])
    asm.push(3, [9])  # 1 et 2 perdus
    np.testing.assert_array_equal(asm.take(4)[:, 0], [7, 7, 7, 9])
    assert asm.lost == 2
    assert asm.received == 2


def test_assembler_ignores_duplicates() -> None:
    asm = FrameAssembler(1)
    asm.push(5, [1])
    asm.push(5, [2])
    asm.push(4, [3])
    asm.push(6, [4])
    np.testing.assert_array_equal(asm.take(2)[:, 0], [1, 4])
    assert asm.dropped == 2 and asm.lost == 0


def test_assembler_keeps_only_configured_channels() -> None:
    asm = FrameAssembler(2)
    asm.push(0, [1, 2, 3, 4])
    np.testing.assert_array_equal(asm.take(1), [[1, 2]])


def test_assembler_rejects_short_frame() -> None:
    with pytest.raises(MuscleBitError):
        FrameAssembler(4).push(0, [1, 2])


def test_assembler_take_too_many() -> None:
    with pytest.raises(ValueError):
        FrameAssembler(1).take(1)


# --------------------------------------------------------------------------
# MuscleBitSource
# --------------------------------------------------------------------------


def test_source_attributes_before_start() -> None:
    src = make_source(make_fake_plux([]), ports=[1, 3])
    assert src.fs == 1000.0
    assert src.n_channels == 2
    assert not src.is_running
    assert src.lost_samples == 0


def test_source_requires_ports() -> None:
    with pytest.raises(ValueError):
        MuscleBitSource(ports=[], plux_module=make_fake_plux([]))


def test_read_before_start_raises() -> None:
    with pytest.raises(RuntimeError):
        make_source(make_fake_plux([])).read(1)


def test_start_configures_device() -> None:
    plux = make_fake_plux([])
    src = make_source(plux, fs=500.0, ports=[1, 2], timeout_s=1.5)
    src.start()
    assert src.is_running
    assert plux.log["address"] == ADDRESS
    assert plux.log["started"] == (500.0, 0b11, 16)
    assert plux.log["timeout_ms"] == 1500
    assert src.transfer is BITALINO_EMG
    assert src.properties["fwVersion"] == "1282"
    src.stop()
    assert not src.is_running
    assert plux.log["stopped"] and plux.log["closed"]


def test_read_returns_mv_blocks() -> None:
    plux = make_fake_plux(frames_from(list(range(100))))
    src = make_source(plux)
    src.start()
    first = src.read(30)
    second = src.read(30)
    assert first.shape == (30, 4) and first.dtype == np.float64
    expected = BITALINO_EMG.to_mv([[s * 10 + c for c in range(4)] for s in range(30, 60)])
    np.testing.assert_allclose(second, expected)
    src.stop()


def test_read_fills_lost_samples() -> None:
    seqs = [0, 1, 2, 6, 7]  # 3, 4, 5 perdus
    src = make_source(make_fake_plux(frames_from(seqs)))
    src.start()
    out = src.read(8)
    assert out.shape == (8, 4)
    np.testing.assert_allclose(out[3:6], np.repeat(out[2:3], 3, axis=0))
    assert src.lost_samples == 3
    src.stop()


def test_read_timeout_raises() -> None:
    src = make_source(make_fake_plux(frames_from([0, 1])), timeout_s=2.0)
    src.start()
    with pytest.raises(MuscleBitError, match="Plus de données"):
        src.read(10)
    src.stop()


def test_discovery_uses_single_device() -> None:
    plux = make_fake_plux([], devices=[("BTH11:22:33:44:55:66", "MuscleBIT")])
    src = MuscleBitSource(address="", plux_module=plux)
    src.start()
    assert src.address == "BTH11:22:33:44:55:66"
    src.stop()


@pytest.mark.parametrize(
    ("devices", "message"),
    [([], "Aucun appareil"), ([("A", "x"), ("B", "y")], "Plusieurs appareils")],
)
def test_discovery_errors(devices: list[tuple[str, str]], message: str) -> None:
    src = MuscleBitSource(address="", plux_module=make_fake_plux([], devices=devices))
    with pytest.raises(MuscleBitError, match=message):
        src.start()
    assert not src.is_running


def test_connection_failure_is_explained() -> None:
    src = make_source(make_fake_plux([], fail_connect=True))
    with pytest.raises(MuscleBitError, match="Connexion impossible"):
        src.start()
    assert not src.is_running


def test_biosignalsplux_transfer_selected() -> None:
    src = make_source(make_fake_plux([], description="biosignalsplux"))
    src.start()
    assert src.transfer is BIOSIGNALSPLUX_EMG
    src.stop()


def test_stop_is_idempotent() -> None:
    src = make_source(make_fake_plux([]))
    src.stop()
    src.start()
    src.stop()
    src.stop()
    assert not src.is_running


def test_search_devices_lists_hubs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from a2m.core.sources import muscle_bit

    plux = make_fake_plux([], devices=[("BTH11:22:33:44:55:66", "MuscleBIT")])
    monkeypatch.setattr(muscle_bit, "load_plux", lambda _d: (plux, []))
    assert muscle_bit.search_devices(tmp_path) == [("BTH11:22:33:44:55:66", "MuscleBIT")]

    class Broken:
        @staticmethod
        def findDevices() -> list[tuple[str, str]]:  # noqa: N802
            raise RuntimeError("Bluetooth adapter not found")

    plux.BaseDev = Broken  # type: ignore[attr-defined]
    with pytest.raises(MuscleBitError, match="Bluetooth adapter"):
        muscle_bit.search_devices(tmp_path)
