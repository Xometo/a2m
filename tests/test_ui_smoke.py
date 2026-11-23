"""Tests de fumée de l'interface, sans écran (plateforme Qt « offscreen »)."""

import os
import time
from collections.abc import Iterator

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from a2m.core.config import Config  # noqa: E402
from a2m.ui.main_window import NAV_ITEMS, MainWindow  # noqa: E402
from a2m.ui.pages.live import LivePage  # noqa: E402
from a2m.ui.theme.manager import ThemeManager, load_fonts  # noqa: E402
from a2m.ui.theme.palette import DARK, LIGHT  # noqa: E402


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    assert isinstance(instance, QApplication)
    return instance


@pytest.fixture
def window(app: QApplication) -> Iterator[MainWindow]:
    theme = ThemeManager(app, "dark")
    win = MainWindow(Config(), theme)
    win.show()
    yield win
    win.close()
    theme.deleteLater()


def _pump(seconds: float) -> None:
    """Fait tourner la boucle d'événements Qt pendant `seconds`."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        time.sleep(0.005)


def test_fonts_load(app: QApplication) -> None:
    families = load_fonts()
    assert "Inter" in families


@pytest.mark.parametrize("preference", ["dark", "light", "system"])
def test_window_builds_in_every_theme(app: QApplication, preference: str) -> None:
    theme = ThemeManager(app, preference)
    win = MainWindow(Config(), theme)
    assert set(win.pages) == {item.key for item in NAV_ITEMS}
    assert win.current_page_key() == "dashboard"
    assert theme.palette.accent in app.styleSheet()
    win.close()


def test_navigation(window: MainWindow) -> None:
    for item in NAV_ITEMS:
        window.show_page(item.key)
        assert window.current_page_key() == item.key
        assert window.sidebar.current() == item.key


def test_theme_toggle(app: QApplication, window: MainWindow) -> None:
    theme = window._theme
    assert theme.palette is DARK
    theme.toggle()
    assert theme.palette is LIGHT
    assert LIGHT.surface in app.styleSheet()
    theme.toggle()
    assert theme.palette is DARK


def test_live_acquisition_simulated(window: MainWindow) -> None:
    """Démarre la source simulée, reçoit des données puis s'arrête proprement."""
    window.show_page("live")
    live = window.pages["live"]
    assert isinstance(live, LivePage)
    received: list[int] = []
    window.controller.block_ready.connect(lambda block: received.append(len(block)))
    stats = []
    window.controller.stats_updated.connect(stats.append)
    stopped: list[bool] = []
    window.controller.stopped.connect(lambda: stopped.append(True))

    live.start_acquisition()
    assert window.controller.is_running
    _pump(1.3)
    window.controller.stop()
    _pump(0.1)

    assert sum(received) > 500
    assert stats and stats[-1].total_samples == sum(received)
    assert stopped == [True]
    assert not window.controller.is_running
    assert window.controller.source_info is None
