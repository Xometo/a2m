"""Tests de RateMeter."""

import pytest

from a2m.core.rate_meter import RateMeter


def test_rate_none_before_two_blocks() -> None:
    meter = RateMeter(window_s=2.0)
    assert meter.rate(0.0) is None
    meter.add(50, 0.0)
    assert meter.rate(0.0) is None


def test_rate_constant_stream() -> None:
    meter = RateMeter(window_s=2.0)
    for k in range(21):  # 50 échantillons toutes les 50 ms = 1000 Hz
        meter.add(50, k * 0.05)
    assert meter.rate(1.0) == pytest.approx(1000.0)
    assert meter.total_samples == 21 * 50


def test_rate_forgets_old_blocks() -> None:
    meter = RateMeter(window_s=1.0)
    for k in range(10):  # 500 Hz pendant 0,5 s
        meter.add(25, k * 0.05)
    for k in range(10, 60):  # puis 1000 Hz
        meter.add(50, k * 0.05)
    assert meter.rate(2.95) == pytest.approx(1000.0)


def test_rate_none_after_long_silence() -> None:
    meter = RateMeter(window_s=1.0)
    meter.add(50, 0.0)
    meter.add(50, 0.05)
    assert meter.rate(5.0) is None


def test_reset() -> None:
    meter = RateMeter()
    meter.add(50, 0.0)
    meter.add(50, 0.05)
    meter.reset()
    assert meter.total_samples == 0
    assert meter.rate(0.05) is None


def test_invalid_window() -> None:
    with pytest.raises(ValueError):
        RateMeter(window_s=0)
