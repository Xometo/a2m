"""Tests de fumée de l'interface, sans écran (plateforme Qt « offscreen »)."""

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, Qt  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

from a2m.core.config import Config  # noqa: E402
from a2m.core.dataset import read_session  # noqa: E402
from a2m.core.mapping import FINGERS, GestureMapping, HandPose, load_mapping  # noqa: E402
from a2m.core.protocol import ProtocolSettings  # noqa: E402
from a2m.ui.main_window import NAV_ITEMS, MainWindow  # noqa: E402
from a2m.ui.pages.live import LivePage  # noqa: E402
from a2m.ui.pages.mapping import MappingPage  # noqa: E402
from a2m.ui.pages.record import RecordPage  # noqa: E402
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


# ----------------------------------------------------------------------
# Enregistrement guidé
# ----------------------------------------------------------------------


def _short_settings(cfg: Config) -> ProtocolSettings:
    """Séance de 1,2 s : repos 0,2 s puis 2 × (geste 0,3 s + repos 0,2 s)."""
    return ProtocolSettings.from_config(
        cfg, gestures=("main_fermee", "pince"), gesture_s=0.3, rest_s=0.2,
        lead_in_s=0.2, reps=1, transition_pre_s=0.05, transition_post_s=0.1,
    )  # fmt: skip


@pytest.fixture
def record_window(app: QApplication, tmp_path: Path) -> Iterator[MainWindow]:
    theme = ThemeManager(app, "light")
    win = MainWindow(Config(sessions_dir=tmp_path), theme)
    win.show()
    win.show_page("record")
    yield win
    win.controller.stop()
    win.close()
    theme.deleteLater()


def _pump_until(predicate: Callable[[], bool], timeout: float) -> None:
    end = time.monotonic() + timeout
    while not predicate() and time.monotonic() < end:
        QCoreApplication.processEvents()
        time.sleep(0.005)


def test_record_full_session(record_window: MainWindow, tmp_path: Path) -> None:
    """Séance complète sur la source simulée : CSV + JSON écrits, acquisition arrêtée."""
    page = record_window.pages["record"]
    assert isinstance(page, RecordPage)
    finished: list[Path] = []
    page.recording_finished.connect(finished.append)

    assert page.start_recording(_short_settings(Config()))
    assert page.is_recording and record_window.controller.is_running
    _pump_until(lambda: bool(finished), timeout=5.0)
    _pump_until(lambda: not record_window.controller.is_running, timeout=2.0)

    assert finished, page.last_message
    assert not page.is_recording
    assert not record_window.controller.is_running  # la page avait lancé la source
    df, meta = read_session(finished[0])
    assert len(df) == 1200
    assert df["label"].tolist()[:200] == ["repos"] * 200
    assert set(df["label"]) == {"repos", "main_fermee", "pince"}
    assert meta["source"] == "Simulée"
    assert meta["protocol"]["gestures"] == ["main_fermee", "pince"]
    assert not list(tmp_path.glob("*.partial"))


def test_record_uses_running_acquisition(record_window: MainWindow) -> None:
    """Si une acquisition tourne déjà, la séance l'utilise et la laisse tourner."""
    page = record_window.pages["record"]
    assert isinstance(page, RecordPage)
    live = record_window.pages["live"]
    assert isinstance(live, LivePage)
    finished: list[Path] = []
    page.recording_finished.connect(finished.append)

    live.start_acquisition()
    assert page.start_recording(_short_settings(Config()))
    _pump_until(lambda: bool(finished), timeout=5.0)
    assert finished
    assert record_window.controller.is_running


def test_record_cancel_and_source_loss(record_window: MainWindow, tmp_path: Path) -> None:
    """Annulation et arrêt de la source : aucun fichier ne reste."""
    page = record_window.pages["record"]
    assert isinstance(page, RecordPage)
    cancelled: list[str] = []
    page.recording_cancelled.connect(cancelled.append)

    assert page.start_recording(_short_settings(Config()))
    _pump(0.3)
    page.cancel_recording()
    _pump_until(lambda: not record_window.controller.is_running, timeout=2.0)
    assert len(cancelled) == 1 and not page.is_recording
    assert not any(tmp_path.iterdir())

    assert page.start_recording(_short_settings(Config()))
    _pump(0.3)
    record_window.controller.stop()  # ex. bouton Arrêter de la page live
    _pump(0.2)
    assert len(cancelled) == 2 and "abandonnée" in cancelled[-1]
    assert not any(tmp_path.iterdir())


def test_record_form_validation(record_window: MainWindow) -> None:
    page = record_window.pages["record"]
    assert isinstance(page, RecordPage)
    for check in page._gesture_checks.values():
        check.setChecked(False)
    assert not page._start_btn.isEnabled()
    assert not page.start_recording()
    page._gesture_checks["pince"].setChecked(True)
    assert page._start_btn.isEnabled()
    assert page.settings_from_form().gestures == ("pince",)


# ----------------------------------------------------------------------
# Mapping geste → doigts
# ----------------------------------------------------------------------


@pytest.fixture
def mapping_page(app: QApplication, tmp_path: Path) -> Iterator[MappingPage]:
    page = MappingPage(Config(mapping_path=tmp_path / "models" / "mapping.json"), DARK)
    page.show()
    yield page
    page.close()


def test_mapping_page_defaults(mapping_page: MappingPage) -> None:
    assert mapping_page.current_gesture == "repos"
    assert not mapping_page.is_dirty
    assert mapping_page.mapping == GestureMapping().ensure(mapping_page.mapping.labels)
    mapping_page.select_gesture("main_fermee")
    assert mapping_page.hand_view.pose == HandPose.uniform(1.0)
    assert mapping_page._sliders["index"].value() == 100


def test_mapping_slider_table_and_save(mapping_page: MappingPage, tmp_path: Path) -> None:
    saved: list[GestureMapping] = []
    mapping_page.mapping_saved.connect(saved.append)
    mapping_page.select_gesture("pince")
    mapping_page._sliders["majeur"].setValue(40)

    pose = mapping_page.mapping.pose_for("pince")
    assert pose.to_dict()["majeur"] == pytest.approx(0.4)
    assert mapping_page.hand_view.pose == pose
    row = mapping_page._labels.index("pince")
    cell = mapping_page._table.item(row, FINGERS.index("majeur"))
    assert float(cell.data(Qt.ItemDataRole.EditRole)) == pytest.approx(0.4)
    assert mapping_page.is_dirty

    # Édition dans le tableau d'un autre geste : il devient le geste courant.
    other = mapping_page._table.item(mapping_page._labels.index("pointer"), 0)
    other.setData(Qt.ItemDataRole.EditRole, 0.25)
    assert mapping_page.current_gesture == "pointer"
    assert mapping_page._sliders["pouce"].value() == 25

    assert mapping_page.save()
    assert not mapping_page.is_dirty and len(saved) == 1
    reloaded = load_mapping(tmp_path / "models" / "mapping.json")
    assert reloaded.pose_for("pince").to_dict()["majeur"] == pytest.approx(0.4)
    assert reloaded.pose_for("pointer").to_dict()["pouce"] == pytest.approx(0.25)


def test_mapping_reset_and_reload(mapping_page: MappingPage) -> None:
    mapping_page.select_gesture("pince")
    mapping_page.set_current_pose(HandPose.uniform(0.5))
    mapping_page.reset_current()
    assert not mapping_page.is_dirty
    mapping_page.set_current_pose(HandPose.uniform(0.5))
    mapping_page.reload()  # abandonne les modifications
    assert not mapping_page.is_dirty
    assert mapping_page.mapping.pose_for("pince") == GestureMapping().pose_for("pince")


def test_mapping_invalid_file(app: QApplication, tmp_path: Path) -> None:
    path = tmp_path / "mapping.json"
    path.write_text('{"format_version": 1, "fingers": [], "gestures": {}}', encoding="utf-8")
    page = MappingPage(Config(mapping_path=path), LIGHT)
    assert page._status.text() == "Fichier invalide"
    assert page.is_dirty  # enregistrer remplacera le fichier invalide
    assert page.save()
    assert load_mapping(path) == page.mapping
    page.close()
