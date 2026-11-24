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


def test_live_display_modes_and_spectrum(window: MainWindow) -> None:
    """Les trois modes d'affichage et le spectre fonctionnent pendant l'acquisition."""
    window.show_page("live")
    live = window.pages["live"]
    assert isinstance(live, LivePage)
    live.set_spectrum_visible(True)
    live.start_acquisition()
    _pump(1.6)  # > spectrum_n_fft échantillons à 1 kHz

    live.set_display_mode("both")
    assert live._raw_curves[0].isVisible() and live._filt_curves[0].isVisible()
    live.set_display_mode("raw")
    assert live._raw_curves[0].isVisible() and not live._filt_curves[0].isVisible()
    live.set_display_mode("filtered")
    assert not live._raw_curves[0].isVisible() and live._filt_curves[0].isVisible()

    live._refresh_spectrum()
    freqs, db_raw = live._spectrum_raw.getData()
    _, db_filt = live._spectrum_filt.getData()
    window.controller.stop()
    _pump(0.1)
    live.set_spectrum_visible(False)

    # Atténuation du notch vérifiée de façon déterministe dans test_dsp.py ;
    # ici, la source simulée est aléatoire : on vérifie seulement le calcul.
    assert freqs is not None and db_raw is not None and db_filt is not None
    assert len(freqs) == Config().spectrum_n_fft // 2 + 1
    assert freqs[-1] == 500.0
    assert db_filt.shape == db_raw.shape
