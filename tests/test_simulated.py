"""Tests de SimulatedSource et de l'interface DataSource."""

import time

import numpy as np
import pytest

from a2m.core.sources.base import DataSource
from a2m.core.sources.simulated import SimulatedSource


def test_data_source_is_abstract() -> None:
    """DataSource ne peut pas être instancié directement."""
    with pytest.raises(TypeError):
        DataSource()  # type: ignore[abstract]


def test_shape() -> None:
    src = SimulatedSource(fs=100, n_channels=4, seed=42)
    src.start()
    data = src.read(50)
    src.stop()
    assert data.shape == (50, 4)
    assert data.dtype == np.float64


def test_shape_non_default_channels() -> None:
    src = SimulatedSource(fs=100, n_channels=2, seed=0)
    src.start()
    data = src.read(20)
    src.stop()
    assert data.shape == (20, 2)


def test_fs_and_n_channels() -> None:
    src = SimulatedSource(fs=500, n_channels=3, seed=1)
    assert src.fs == 500.0
    assert src.n_channels == 3


def test_is_running_lifecycle() -> None:
    src = SimulatedSource(fs=100, seed=42)
    assert not src.is_running
    src.start()
    assert src.is_running
    src.stop()
    assert not src.is_running


def test_read_before_start_raises() -> None:
    src = SimulatedSource(fs=100, seed=42)
    with pytest.raises(RuntimeError):
        src.read(10)


def test_reproducible_with_seed() -> None:
    """Deux runs avec la même graine donnent le même signal."""
    src = SimulatedSource(fs=100, n_channels=4, seed=7)
    src.start()
    a = src.read(20)
    src.stop()

    src.start()
    b = src.read(20)
    src.stop()

    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ() -> None:
    src_a = SimulatedSource(fs=100, seed=0)
    src_b = SimulatedSource(fs=100, seed=99)
    src_a.start()
    src_b.start()
    a = src_a.read(20)
    b = src_b.read(20)
    src_a.stop()
    src_b.stop()
    assert not np.array_equal(a, b)


def test_50hz_artifact_present() -> None:
    """Le parasite 50 Hz doit être visible dans le spectre."""
    fs = 1000.0
    src = SimulatedSource(fs=fs, n_channels=1, seed=0, noise_std=0.001, artifact_amp=1.0)
    src.start()
    # 2 s de signal
    n = int(2 * fs)
    data = src.read(n)
    src.stop()

    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    spectrum = np.abs(np.fft.rfft(data[:, 0]))
    idx_50 = int(np.argmin(np.abs(freqs - 50.0)))
    # La raie à 50 Hz doit dominer les raies voisines
    assert spectrum[idx_50] > spectrum[idx_50 - 5] * 2


def test_realtime_cadencing() -> None:
    """read() bloque environ n/fs secondes."""
    fs = 100.0
    n = 20  # 200 ms
    src = SimulatedSource(fs=fs, n_channels=4, seed=42)
    src.start()
    t0 = time.monotonic()
    src.read(n)
    elapsed = time.monotonic() - t0
    src.stop()
    # Tolérance large pour éviter les faux positifs sur machine chargée
    assert 0.15 <= elapsed <= 0.60, f"elapsed={elapsed:.3f}s, attendu ~0.20s"
