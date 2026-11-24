"""Tests de la mise en forme des nombres."""

from a2m.ui.formatting import fmt_duration, fmt_float, fmt_hz, fmt_int


def test_fmt_int() -> None:
    assert fmt_int(197040) == "197 040"
    assert fmt_int(12) == "12"


def test_fmt_float() -> None:
    assert fmt_float(999.74) == "999,7"
    assert fmt_float(1234.5, decimals=2) == "1 234,50"


def test_fmt_hz() -> None:
    assert fmt_hz(1000.0) == "1 000,0 Hz"
    assert fmt_hz(None) == "—"


def test_fmt_duration() -> None:
    assert fmt_duration(197.9) == "00:03:17"
    assert fmt_duration(3600 + 61) == "01:01:01"
    assert fmt_duration(-3) == "00:00:00"


def test_fmt_date_and_seconds() -> None:
    from datetime import datetime

    from a2m.ui.formatting import fmt_date, fmt_seconds

    d = datetime(2026, 11, 24, 9, 5)
    assert fmt_date(d) == "24 nov. 2026, 09:05"
    assert fmt_date(d, with_time=False) == "24 nov. 2026"
    assert fmt_date(None) == "—"
    assert fmt_seconds(143.0) == "2 min 23 s"
    assert fmt_seconds(45.4) == "45 s"
    assert fmt_seconds(None) == "—"
