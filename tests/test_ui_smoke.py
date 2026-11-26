"""Tests de fumée de l'interface, sans écran (plateforme Qt « offscreen »)."""

import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QCoreApplication, QObject, Qt, pyqtSignal  # noqa: E402
from PyQt6.QtWidgets import QApplication, QProgressBar  # noqa: E402

from a2m.core.config import Config  # noqa: E402
from a2m.core.dataset import read_session  # noqa: E402
from a2m.core.mapping import FINGERS, GestureMapping, HandPose, load_mapping  # noqa: E402
from a2m.core.protocol import ProtocolSettings  # noqa: E402
from a2m.core.sources.simulated import SimulatedSource  # noqa: E402
from a2m.ui.main_window import NAV_ITEMS, MainWindow  # noqa: E402
from a2m.ui.pages.live import LivePage  # noqa: E402
from a2m.ui.pages.mapping import MappingPage  # noqa: E402
from a2m.ui.pages.record import RecordPage  # noqa: E402
from a2m.ui.pages.sessions import SessionsPage  # noqa: E402
from a2m.ui.pages.settings import SettingsPage  # noqa: E402
from a2m.ui.theme.manager import apply_theme  # noqa: E402
from a2m.ui.theme.palette import PALETTE  # noqa: E402
from a2m.ui.widgets.hand_view import HandView  # noqa: E402


@pytest.fixture(autouse=True)
def simulated_default_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests sans matériel : la source proposée par défaut est la source simulée."""
    from a2m.ui.widgets import source_picker

    monkeypatch.setattr(source_picker, "DEFAULT_SOURCE", source_picker.SOURCE_SIMULATED)


@pytest.fixture(scope="module")
def app() -> QApplication:
    instance = QApplication.instance() or QApplication([])
    assert isinstance(instance, QApplication)
    return instance


@pytest.fixture
def window(app: QApplication) -> Iterator[MainWindow]:
    win = MainWindow(Config(), apply_theme(app))
    win.show()
    yield win
    win.close()
    win.deleteLater()


def _pump(seconds: float) -> None:
    """Fait tourner la boucle d'événements Qt pendant `seconds`."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        QCoreApplication.processEvents()
        time.sleep(0.005)


def test_window_builds(app: QApplication) -> None:
    palette = apply_theme(app)
    assert palette is PALETTE
    win = MainWindow(Config(), palette)
    assert set(win.pages) == {item.key for item in NAV_ITEMS}
    assert win.current_page_key() == "dashboard"
    assert PALETTE.accent in app.styleSheet()
    win.close()


def test_logo_and_window_icon(window: MainWindow) -> None:
    """Le logo est livré avec le paquet et sert d'icône de fenêtre et de logo de la barre."""
    from a2m.ui.branding import app_icon, ico_path, logo_pixmap

    # Icône .ico livrée avec le paquet : lue par Windows pour la barre des tâches.
    ico = ico_path()
    assert ico is not None and ico.suffix == ".ico" and ico.stat().st_size > 0

    pixmap = logo_pixmap(44, 2.0)
    assert not pixmap.isNull() and pixmap.width() == 88
    assert pixmap.toImage().hasAlphaChannel()  # coins transparents autour du badge
    assert not app_icon().isNull()
    assert not window.windowIcon().isNull()
    assert window.sidebar._logo.pixmap() is not None

    from a2m.ui.branding import APP_USER_MODEL_ID
    from a2m.ui.window_chrome import set_taskbar_identity

    # Sans écran (offscreen), pas de vraie fenêtre Windows : l'appel échoue sans erreur.
    assert set_taskbar_identity(window, APP_USER_MODEL_ID) in (True, False)


def test_navigation(window: MainWindow) -> None:
    for item in NAV_ITEMS:
        window.show_page(item.key)
        assert window.current_page_key() == item.key
        assert window.sidebar.current() == item.key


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

    connected: list[bool] = []
    window.controller.connected.connect(lambda: connected.append(True))
    live.start_acquisition()
    assert window.controller.is_running
    assert window.sidebar._source_pill.text() == "Connexion…"  # avant le démarrage de la source
    _pump(1.3)
    assert connected == [True] and window.controller.is_connected
    assert window.sidebar._source_pill.text() == "Acquisition en cours"
    window.controller.stop()
    _pump(0.1)

    assert sum(received) > 500
    assert stats and stats[-1].total_samples == sum(received)
    assert stopped == [True]
    assert not window.controller.is_running
    assert window.controller.source_info is None


class _BrokenSource(SimulatedSource):
    """Source simulée qui perd la connexion après quelques blocs (ex. hub éteint)."""

    def __init__(self, fail_on_start: bool = False) -> None:
        super().__init__(fs=1000, n_channels=4, seed=0)
        self._fail_on_start = fail_on_start
        self._reads = 0

    def start(self) -> None:
        if self._fail_on_start:
            raise RuntimeError("Aucun appareil PLUX trouvé")
        super().start()

    def read(self, n: int) -> np.ndarray:
        self._reads += 1
        if self._reads > 3:
            raise RuntimeError("Plus de données depuis 2 s")
        return super().read(n)


@pytest.mark.parametrize("fail_on_start", [True, False])
def test_source_failure_is_reported(window: MainWindow, fail_on_start: bool) -> None:
    """Une erreur de la source arrête l'acquisition et s'affiche, sans tuer le thread en silence."""
    errors: list[str] = []
    stopped: list[bool] = []
    window.controller.failed.connect(errors.append)
    window.controller.stopped.connect(lambda: stopped.append(True))

    window.controller.start(_BrokenSource(fail_on_start), "Test")
    _pump_until(lambda: bool(stopped), timeout=3.0)

    assert len(errors) == 1 and stopped == [True]
    assert window.controller.is_connected is False
    assert not window.controller.is_running
    assert window.sidebar._source_pill.text() == "Erreur"
    assert errors[0] in window.sidebar._source_detail.text()


def test_source_picker_offers_musclebit(window: MainWindow) -> None:
    """Le MuscleBIT est proposé ; la source est créée sans se connecter (connexion au start)."""
    from a2m.core.sources.muscle_bit import MuscleBitSource
    from a2m.ui.widgets.source_picker import SOURCE_MUSCLE_BIT

    live = window.pages["live"]
    assert isinstance(live, LivePage)
    live._picker.combo.setCurrentText(SOURCE_MUSCLE_BIT)
    source = live._picker.create_source()
    assert isinstance(source, MuscleBitSource)
    assert source.n_channels == 4 and source.fs == 1000.0 and not source.is_running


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
    win = MainWindow(
        Config(sessions_dir=tmp_path, models_dir=tmp_path / "models"), apply_theme(app)
    )
    win.show()
    win.show_page("record")
    yield win
    win.controller.stop()
    win.close()
    win.deleteLater()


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
    page = MappingPage(Config(mapping_path=tmp_path / "models" / "mapping.json"), PALETTE)
    page.show()
    yield page
    page.shutdown()
    page.close()
    page.deleteLater()


def test_mapping_page_defaults(mapping_page: MappingPage) -> None:
    assert mapping_page.current_gesture == "repos"
    assert not mapping_page.is_dirty
    assert mapping_page.mapping == GestureMapping().ensure(mapping_page.mapping.labels)
    assert mapping_page.hand_view is None or mapping_page.hand_view.pose is not None
    mapping_page.select_gesture("main_fermee")
    hand = mapping_page.ensure_hand_loaded()
    assert hand.pose == HandPose.uniform(1.0)  # pose courante appliquée à la création
    assert mapping_page._sliders["index"].value() == 100


def test_mapping_slider_table_and_save(mapping_page: MappingPage, tmp_path: Path) -> None:
    saved: list[GestureMapping] = []
    mapping_page.mapping_saved.connect(saved.append)
    mapping_page.ensure_hand_loaded()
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
    page = MappingPage(Config(mapping_path=path), PALETTE)
    assert page._status.text() == "Fichier invalide"
    assert page.is_dirty  # enregistrer remplacera le fichier invalide
    assert page.save()
    assert load_mapping(path) == page.mapping
    page.close()


# ----------------------------------------------------------------------
# Page Sessions
# ----------------------------------------------------------------------


@pytest.fixture
def sessions_window(app: QApplication, tmp_path: Path) -> Iterator[MainWindow]:
    win = MainWindow(
        Config(sessions_dir=tmp_path, models_dir=tmp_path / "models"), apply_theme(app)
    )
    win.show()
    yield win
    win.controller.stop()
    win.close()
    win.deleteLater()


def test_sessions_empty_state(sessions_window: MainWindow) -> None:
    page = sessions_window.pages["sessions"]
    assert isinstance(page, SessionsPage)
    sessions_window.show_page("sessions")
    assert page.sessions == [] and page._stack.currentIndex() == 0
    page.new_session_requested.emit()
    assert sessions_window.current_page_key() == "record"


def test_sessions_list_details_notes_delete(sessions_window: MainWindow, tmp_path: Path) -> None:
    from tests.test_sessions import _record

    _record(tmp_path, "s_old", "2026-11-20T10:00:00")
    _record(tmp_path, "s_new", "2026-11-24T09:00:00")
    page = sessions_window.pages["sessions"]
    assert isinstance(page, SessionsPage)
    sessions_window.show_page("sessions")  # relit le dossier

    assert [s.session_id for s in page.sessions] == ["s_new", "s_old"]
    assert page._list.item(0, 0).text() == "24 nov. 2026, 09:00"
    assert page.details is not None and page.details.summary.session_id == "s_new"
    assert page._stats["valid"].text().endswith("%")
    assert page._gestures.rowCount() == 3  # main fermée, pince, repos
    assert page._quality_rows[3][2].text() == "Faible"  # voie 4 atténuée
    assert page._state_pill.text() == "À vérifier"

    page.select_session("s_old")
    assert page.details.summary.session_id == "s_old"

    page._notes.setPlainText("ch2 repositionnée")
    assert page._save_notes_btn.isEnabled()
    assert page.save_notes()
    assert not page._save_notes_btn.isEnabled()
    assert read_session(tmp_path / "s_old.csv")[1]["notes"] == "ch2 repositionnée"

    assert page.delete_selected()
    assert not (tmp_path / "s_old.csv").exists() and not (tmp_path / "s_old.json").exists()
    assert [s.session_id for s in page.sessions] == ["s_new"]
    assert page.details.summary.session_id == "s_new"


def test_sessions_replay_in_live(sessions_window: MainWindow, tmp_path: Path) -> None:
    from tests.test_sessions import _record

    path = _record(tmp_path, "s_replay", "2026-11-24T09:00:00")
    sessions_window.show_page("sessions")
    page = sessions_window.pages["sessions"]
    assert isinstance(page, SessionsPage)
    received: list[int] = []
    sessions_window.controller.block_ready.connect(lambda b: received.append(len(b)))
    page._replay_btn.click()
    assert sessions_window.current_page_key() == "live"
    assert sessions_window.controller.is_running
    info = sessions_window.controller.source_info
    assert info is not None and info.label == "Rejeu CSV"
    _pump(0.4)
    assert sum(received) > 0
    assert path.exists()  # le rejeu ne modifie pas la session


def test_mapping_hand_loads_in_background(app: QApplication, tmp_path: Path) -> None:
    """À la première ouverture, un indicateur s'affiche puis la main 3D le remplace."""
    page = MappingPage(Config(mapping_path=tmp_path / "m.json"), PALETTE)
    assert page.hand_view is None
    # La vue OpenGL existe dès la construction (vide) : l'ajouter à une fenêtre déjà
    # affichée obligerait Windows à recréer la fenêtre (elle se fermerait et rouvrirait).
    assert isinstance(page._hand, HandView) and not page._hand.is_loaded
    page.show()  # démarre le chargement en arrière-plan
    assert page._hand_stack.currentWidget() is page._loading
    assert page._loading.spinner.is_spinning
    _pump_until(lambda: page.hand_view is not None, timeout=10.0)
    assert page.hand_view is not None
    assert page._hand_stack.currentWidget() is page.hand_view
    assert not page._loading.spinner.is_spinning
    assert page._recenter_btn.isEnabled() == page.hand_view.is_3d_available
    page.close()


def test_dashboard_coverage(sessions_window: MainWindow, tmp_path: Path) -> None:
    """La carte suit les sessions enregistrées et l'objectif d'entraînement."""
    from a2m.ui.pages.dashboard import DashboardPage
    from tests.test_sessions import _record

    page = sessions_window.pages["dashboard"]
    assert isinstance(page, DashboardPage)
    sessions_window.show_page("dashboard")
    assert page._coverage_pill.text() == "Aucune session"
    rows = page.gesture_list.rows
    assert [r.gesture for r in rows] == list(Config().gestures)
    assert all(r.recall is None and r.level == "neutral" for r in rows)
    assert "au moins 2 sessions" in page._coverage_note.text()
    page._coverage_btn.click()
    assert sessions_window.current_page_key() == "record"

    _record(tmp_path, "s1", "2026-11-22T09:00:00")
    _record(tmp_path, "s2", "2026-11-24T09:00:00")
    sessions_window.show_page("dashboard")  # relit les sessions
    cov = page.coverage
    assert cov is not None and len(cov.sessions) == 2
    assert page._coverage_pill.text() == "À compléter"
    assert "encore 1 session" in page._coverage_pill.toolTip()
    volumes = {r.gesture: r.volume for r in page.gesture_list.rows}
    assert volumes["main_fermee"] == "4 rép. · 2 sessions"  # 2 répétitions × 2 sessions
    assert volumes["pointer"] == "0 rép. · 0 session"
    page.shutdown()  # estimation en arrière-plan (sans modèle) terminée
    _pump(0.05)
    assert not page.is_estimating and not page._estimate_spinner.isVisible()
    page._coverage_btn.click()
    assert sessions_window.current_page_key() == "sessions"


def _dashboard_with_model(tmp_path: Path, with_confusion: bool):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    from a2m.core.ml import load_sessions, loso, save_model, train_model
    from a2m.ui.acquisition_controller import AcquisitionController
    from a2m.ui.pages.dashboard import DashboardPage
    from tests.test_ml import write_session

    cfg = replace(Config(), sessions_dir=tmp_path / "sessions", models_dir=tmp_path / "models")
    paths = [write_session(cfg.sessions_dir, f"2026112{i}_100000", seed=i) for i in range(3)]
    sessions = load_sessions(paths, cfg)
    if with_confusion:
        model = train_model(sessions, "lda", cfg, loso(sessions, "lda", cfg))
        # Confusion choisie : « pince » souvent prise pour « pointer ».
        classes = model.classes
        confusion = np.diag([50] * len(classes))
        i, j = classes.index("pince"), classes.index("pointer")
        confusion[i, i], confusion[i, j] = 30, 20
        confusion[j, j], confusion[j, i] = 41, 9
        model = replace(model, loso_classes=classes, loso_confusion=confusion.tolist())
    else:
        model = train_model(sessions, "lda", cfg)  # modèle d'avant l'estimation par geste
    save_model(model, cfg.models_dir)
    page = DashboardPage(cfg, AcquisitionController(cfg), PALETTE)
    return cfg, page


def test_dashboard_gesture_estimates(app: QApplication, tmp_path: Path) -> None:
    """Chaque geste affiche le rappel LOSO du modèle actif, son verdict et sa confusion."""
    from tests.test_ml import write_session

    cfg, page = _dashboard_with_model(tmp_path, with_confusion=True)
    page.refresh_coverage()
    assert not page.is_estimating  # confusion lue dans le modèle : rien à calculer
    rows = {r.gesture: r for r in page.gesture_list.rows}
    assert set(rows) == {*cfg.gestures, "repos"}
    pince = rows["pince"]
    assert pince.recall == pytest.approx(0.6) and pince.level == "error"
    assert pince.detail == "Souvent pris pour Pointer · 40 %"
    assert rows["pointer"].level == "warn"
    assert rows["main_fermee"].level == "ok"
    assert rows["main_fermee"].detail == "Aucune confusion notable"
    assert rows["repos"].volume == "entre les gestes"
    widget = page.gesture_list.row_widget("pince")
    assert widget.percent_label.text() == "60 %"
    assert widget.pill.text() == "Fragile"
    assert widget.bar.value == pytest.approx(0.6)
    assert "Mesurée sur 3 sessions" in page._coverage_note.text()

    # Session plus récente que le modèle : signalée dans la note.
    write_session(cfg.sessions_dir, "20261130_100000", seed=9)
    page.refresh_coverage()
    assert "1 session plus récente à intégrer" in page._coverage_note.text()


def test_dashboard_estimates_in_background(app: QApplication, tmp_path: Path) -> None:
    """Modèle sans confusion enregistrée : validation en arrière-plan, puis mise en cache."""
    _cfg, page = _dashboard_with_model(tmp_path, with_confusion=False)
    page.refresh_coverage()
    assert page.is_estimating
    assert all(r.detail == "Estimation en cours…" for r in page.gesture_list.rows)
    _pump_until(lambda: not page.is_estimating and page.estimates, timeout=30.0)
    _pump(0.05)
    assert set(page.estimates) == {"main_fermee", "main_ouverte", "pince", "pointer", "repos"}
    assert all(r.recall is not None for r in page.gesture_list.rows)
    assert "Validation sur les 3 sessions du modèle actif" in page._coverage_note.text()
    page.refresh_coverage()  # même modèle, mêmes sessions : résultat repris du cache
    assert not page.is_estimating and page.estimates
    page.shutdown()


# ----------------------------------------------------------------------
# Page Paramètres
# ----------------------------------------------------------------------


@pytest.fixture
def settings_page(app: QApplication, tmp_path: Path) -> Iterator[SettingsPage]:
    page = SettingsPage(Config(), PALETTE, settings_path=tmp_path / "settings.json")
    page.show()
    yield page
    page.close()
    page.deleteLater()


def test_settings_edit_save_restart(settings_page: SettingsPage, tmp_path: Path) -> None:
    import json

    page = settings_page
    assert not page.is_dirty and not page._save_btn.isEnabled()
    assert not page._banner.isVisible()

    page.set_value("protocol_reps", 3)
    page.set_value("protocol_shuffle", True)
    assert page.is_dirty and page._save_btn.isEnabled()
    assert page._status.text() == "Modifications non enregistrées"

    restarts: list[bool] = []
    page.restart_requested.connect(lambda: restarts.append(True))
    assert page.save()
    data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert data["settings"] == {"protocol_reps": 3, "protocol_shuffle": True}
    assert page.needs_restart and page._restart_btn.isVisible()
    page._restart_btn.click()
    assert restarts == [True]


def test_settings_validation_revert_defaults(settings_page: SettingsPage) -> None:
    page = settings_page
    page.set_value("window_ms", 150)
    page.set_value("step_ms", 200)  # pas > fenêtre : incohérent
    assert page._status.text() == "À corriger"
    assert not page._save_btn.isEnabled() and page._banner.isVisible()
    assert not page.save()

    page.revert()
    assert not page.is_dirty and page.edited == Config()
    page.set_value("notch_freq", 60)
    page.reset_defaults()
    assert page.edited.notch_freq == Config().notch_freq


def test_settings_musclebit_address(settings_page: SettingsPage, tmp_path: Path) -> None:
    """L'adresse du hub se saisit en texte ; mauvaise adresse refusée, MAC nue préfixée BTH."""
    import json

    page = settings_page
    page.set_value("muscle_bit_address", "98:d3:11")
    assert page._status.text() == "À corriger" and not page._save_btn.isEnabled()

    page.set_value("muscle_bit_address", "98:d3:11:fe:39:8f")
    assert page.edited.muscle_bit_address == "BTH98:D3:11:FE:39:8F"
    assert page.save()
    data = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))
    assert data["settings"] == {"muscle_bit_address": "BTH98:D3:11:FE:39:8F"}

    page.set_value("muscle_bit_address", "")  # retour à la recherche automatique
    assert page.edited.muscle_bit_address == ""


def test_settings_page_shows_load_warnings(app: QApplication, tmp_path: Path) -> None:
    page = SettingsPage(
        Config(), PALETTE, tmp_path / "s.json", load_warnings=["Réglage inconnu ignoré : x."]
    )
    page.show()
    assert page._banner.isVisible() and "inconnu" in page._banner_text.text()
    page.close()


# --------------------------------------------------------------------------
# Entraînement
# --------------------------------------------------------------------------


def test_training_page_end_to_end(app: QApplication, tmp_path: Path) -> None:
    """Sessions synthétiques → LOSO dans un thread → résultats → modèle enregistré."""
    from dataclasses import replace

    from a2m.core.ml import LinearModel, read_history
    from a2m.ui.pages.dashboard import DashboardPage
    from a2m.ui.pages.training import TrainingPage
    from tests.test_ml import write_session

    sessions_dir = tmp_path / "sessions"
    for i in range(3):
        write_session(sessions_dir, f"2026112{i}_100000", seed=i)
    cfg = replace(Config(), sessions_dir=sessions_dir, models_dir=tmp_path / "models")

    page = TrainingPage(cfg, PALETTE)
    page.show()
    _pump(0.05)
    assert len(page.selected_sessions()) == 3  # source « test » : cochées par défaut
    assert not page._save_btn.isEnabled()

    page.set_selected(set())
    assert not page._train_btn.isEnabled() and not page.start_training()
    page.set_selected({"20261120_100000", "20261121_100000", "20261122_100000"})
    assert page._train_btn.isEnabled()

    assert page.start_training()
    page.wait_for_training()
    _pump_until(lambda: not page.is_training and page.outcome is not None, timeout=5.0)
    outcome = page.outcome
    assert outcome is not None and outcome.loso.accuracy > 0.9
    assert page.accuracy_card.value_text().endswith("%")
    assert page._confusion_table.rowCount() == 5 and page._folds_table.rowCount() == 3
    assert page._save_btn.isEnabled() and page._train_btn.isEnabled()
    # Fenêtre d'entraînement : ouverte au lancement, poids des 3 plis, puis démonstration.
    dialog = page.training_dialog
    anim = dialog.animation
    assert dialog.isVisible()
    assert anim.folds_seen == 3
    assert anim.n_windows == 12 and anim.is_playing and dialog.current_step == 3
    _pump(0.5)
    anim.grab()  # dessin pendant la démonstration
    assert anim.correct >= 10
    anim.stop()
    anim.grab()  # dessin des poids seuls
    dialog._check_demo_end()
    assert dialog.current_step == 4 and dialog._close_btn.text() == "Fermer"
    dialog.close()
    assert page._show_btn.isEnabled()
    page._show_btn.click()  # rouvre et rejoue
    assert dialog.isVisible() and anim.is_playing
    dialog.close()
    assert not anim.is_animating

    saved: list[Path] = []
    page.model_saved.connect(saved.append)
    path = page.save_model()
    assert path is not None and saved == [path]
    assert LinearModel.load(path).model_id == outcome.model.model_id
    assert [h.model_id for h in read_history(cfg.models_dir)] == [outcome.model.model_id]
    assert page._history_plot.n_points == 1 and not page._save_btn.isEnabled()
    page.close()

    dashboard = DashboardPage(cfg, AcquisitionControllerStub(), PALETTE)  # type: ignore[arg-type]
    dashboard.refresh_models()
    assert dashboard.model_card.value_text().endswith("%")
    assert dashboard.loso_plot.n_points == 1


def test_training_page_reports_failure(app: QApplication, tmp_path: Path) -> None:
    """Sessions incompatibles : message d'échec, pas de résultat, page réutilisable."""
    from dataclasses import replace

    from a2m.ui.pages.training import TrainingPage
    from tests.test_ml import write_session

    sessions_dir = tmp_path / "sessions"
    write_session(sessions_dir, "20261120_100000", seed=0)
    write_session(sessions_dir, "20261121_100000", seed=1, channels=["ch1", "ch2"])
    cfg = replace(Config(), sessions_dir=sessions_dir, models_dir=tmp_path / "models")
    page = TrainingPage(cfg, PALETTE)
    page.show()
    _pump(0.05)
    assert page.start_training()
    page.wait_for_training()
    _pump_until(lambda: not page.is_training, timeout=5.0)
    _pump(0.05)
    assert page.outcome is None
    assert page._progress_text.text().startswith("Échec : Voies différentes")
    assert page._train_btn.isEnabled()
    page.close()


class AcquisitionControllerStub(QObject):
    """Contrôleur minimal pour construire le tableau de bord seul."""

    started = pyqtSignal(object)
    stopped = pyqtSignal()
    connected = pyqtSignal()
    stats_updated = pyqtSignal(object)
    block_ready = pyqtSignal(object)
    failed = pyqtSignal(str)
    is_running = False


# --------------------------------------------------------------------------
# Prédiction
# --------------------------------------------------------------------------


def _prediction_setup(tmp_path: Path, with_model: bool = True):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    from a2m.core.ml import load_sessions, save_model, train_model
    from a2m.ui.acquisition_controller import AcquisitionController
    from a2m.ui.pages.prediction import PredictionPage
    from tests.test_ml import write_session

    cfg = replace(
        Config(),
        sessions_dir=tmp_path / "sessions",
        models_dir=tmp_path / "models",
        mapping_path=tmp_path / "mapping.json",
        finger_travel_s=0.3,
    )
    paths = [write_session(cfg.sessions_dir, f"s{i}", seed=i) for i in range(2)]
    if with_model:
        model = train_model(load_sessions(paths, cfg), "lda", cfg)
        save_model(model, cfg.models_dir)
    controller = AcquisitionController(cfg)
    page = PredictionPage(cfg, controller, PALETTE)
    page.show()
    return cfg, controller, page, paths


def test_prediction_page_replay(app: QApplication, tmp_path: Path) -> None:
    """Rejeu accéléré d'une session : décisions, geste affiché, main qui suit le geste."""
    from a2m.core.sources.csv_replay import CsvReplaySource

    cfg, controller, page, paths = _prediction_setup(tmp_path)
    assert page.model is not None and page._start_btn.isEnabled()
    page.reload_model()  # relecture : pas de lignes de votes en double
    _pump(0.05)
    visible_bars = [w for w in page.findChildren(QProgressBar) if w.isVisible()]
    assert len(visible_bars) == len(page.model.classes)

    controller.start(CsvReplaySource(paths[0], replay_speed=4.0, loop=True), "Rejeu CSV")
    # Boutons à jour dès le signal `started` (avant même le lancement du thread).
    assert page._stop_btn.isEnabled() and not page._start_btn.isEnabled()
    _pump(0.1)
    assert page.predictor is not None
    _pump_until(lambda: len(page.history) > 40, timeout=5.0)
    assert page.current_gesture in page.model.classes
    assert page._gesture_label.text() not in ("", "—")
    labels = {p.smoothed for p in page.history}
    assert len(labels) >= 2  # plusieurs gestes reconnus au fil du rejeu
    _pump_until(lambda: page.pose != HandPose.uniform(0.0), timeout=3.0)
    controller.stop()
    _pump(0.1)
    assert page.predictor is None and page._start_btn.isEnabled()
    page.shutdown()
    page.close()


def test_prediction_page_incompatible_source(app: QApplication, tmp_path: Path) -> None:
    from a2m.core.sources.simulated import SimulatedSource

    _cfg, controller, page, _ = _prediction_setup(tmp_path)
    controller.start(SimulatedSource(fs=1000, n_channels=2, seed=0), "Simulée")
    _pump(0.2)
    assert page.predictor is None
    assert page._stop_btn.isEnabled()  # source incompatible : on peut quand même l'arrêter
    assert page._state_pill.text() == "Source incompatible"
    assert "voies" in page._gesture_sub.text()
    controller.stop()
    _pump(0.1)
    page.shutdown()
    page.close()


def test_prediction_page_without_model(app: QApplication, tmp_path: Path) -> None:
    _cfg, _controller, page, _ = _prediction_setup(tmp_path, with_model=False)
    assert page.model is None and page._vote_rows == {}
    assert all(not w.isVisible() for w in page.findChildren(QProgressBar))
    assert not page._start_btn.isEnabled()
    assert page._training_btn.isVisible()
    page.shutdown()
    page.close()


def test_training_single_simulated_session(app: QApplication, tmp_path: Path) -> None:
    """Sans session MuscleBIT : une session simulée suffit pour essayer toute la chaîne."""
    import json
    from dataclasses import replace

    from a2m.core.ml import read_history
    from a2m.ui.pages.training import TrainingPage
    from tests.test_ml import write_session

    sessions_dir = tmp_path / "sessions"
    csv = write_session(sessions_dir, "20261124_091137", seed=0)
    meta_path = csv.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["source"] = "Simulée"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    cfg = replace(Config(), sessions_dir=sessions_dir, models_dir=tmp_path / "models")

    page = TrainingPage(cfg, PALETTE)
    page.show()
    _pump(0.05)
    assert len(page.selected_sessions()) == 1  # pas de vraie session : la simulée est cochée
    assert page._coverage_pill.text() == "Essai"
    assert "simulées" in page._sessions_text.text()
    assert page.start_training()
    page.wait_for_training()
    _pump_until(lambda: not page.is_training and page.outcome is not None, timeout=5.0)
    assert page.outcome is not None and page.outcome.loso is None
    assert page.accuracy_card.value_text() == "—"
    assert page.save_model() is not None
    history = read_history(cfg.models_dir)
    assert len(history) == 1 and history[0].loso_accuracy is None
    page.close()


def test_prediction_page_buttons(app: QApplication, tmp_path: Path) -> None:
    """Démarrer depuis la page, puis Arrêter : le bouton Arrêter est actif et arrête."""
    _cfg, controller, page, _ = _prediction_setup(tmp_path)
    page._start_btn.click()  # source simulée par défaut, 4 voies à 1 kHz
    assert page._stop_btn.isEnabled() and not page._start_btn.isEnabled()
    assert not page._picker.isEnabled()
    _pump_until(lambda: page.predictor is not None and len(page.history) > 0, timeout=3.0)
    page._stop_btn.click()
    _pump_until(lambda: not controller.is_running, timeout=3.0)
    _pump(0.05)
    assert not page._stop_btn.isEnabled() and page._start_btn.isEnabled()
    assert page._picker.isEnabled()
    page.shutdown()
    page.close()


def test_musclebit_is_default_source(app: QApplication) -> None:
    """Hors tests, la source proposée à l'ouverture est le MuscleBIT."""
    from a2m.ui.widgets import source_picker

    source_picker.DEFAULT_SOURCE = source_picker.SOURCE_MUSCLE_BIT  # rétabli par monkeypatch
    picker = source_picker.SourcePicker(Config())
    assert picker.label() == "MuscleBIT"


def test_custom_gesture_from_mapping_to_record(app: QApplication, tmp_path: Path) -> None:
    """Geste créé dans Mapping doigts → enregistré → proposé dans le protocole."""
    from dataclasses import replace

    from a2m.core.mapping import load_mapping

    cfg = replace(Config(), mapping_path=tmp_path / "mapping.json")
    mapping = MappingPage(cfg, PALETTE)
    assert not mapping._delete_btn.isEnabled()  # repos : geste intégré, non supprimable
    label = mapping.add_gesture("Pouce levé")
    assert label == "pouce_levé" and mapping.current_gesture == label
    assert mapping._table.rowCount() == 6 and mapping._delete_btn.isEnabled()
    with pytest.raises(ValueError, match="existe déjà"):
        mapping.add_gesture("pouce LEVÉ")
    # Création enregistrée tout de suite, sans emporter les autres modifications.
    assert label in load_mapping(cfg.mapping_path).labels and not mapping.is_dirty
    pose = HandPose((0.0, 1.0, 1.0, 1.0, 1.0))
    mapping.set_current_pose(pose)
    assert mapping.is_dirty and mapping.save()
    assert load_mapping(cfg.mapping_path).pose_for(label) == pose

    record = RecordPage(cfg, AcquisitionControllerStub(), PALETTE)  # type: ignore[arg-type]
    assert label in record._gesture_checks
    assert record._gesture_checks[label].text() == "Pouce levé"
    assert label in record.settings_from_form().gestures

    mapping.select_gesture("pince")
    mapping.set_current_pose(HandPose.uniform(0.5))  # modification non enregistrée
    mapping.select_gesture(label)
    assert mapping.remove_current()  # sans bouton Enregistrer
    assert label not in mapping.labels and label not in load_mapping(cfg.mapping_path).labels
    assert mapping.is_dirty  # la modification de « pince » reste à enregistrer
    assert load_mapping(cfg.mapping_path).pose_for("pince") != HandPose.uniform(0.5)
    record.refresh_gestures()
    assert label not in record._gesture_checks
    reloaded = MappingPage(cfg, PALETTE)
    assert label not in reloaded.labels


# --------------------------------------------------------------------------
# Export C
# --------------------------------------------------------------------------


def _export_setup(tmp_path: Path, with_model: bool = True):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    from a2m.core.ml import load_sessions, save_model, train_model
    from a2m.ui.pages.export import ExportPage
    from tests.test_ml import write_session

    cfg = replace(
        Config(),
        sessions_dir=tmp_path / "sessions",
        models_dir=tmp_path / "models",
        export_dir=tmp_path / "export",
    )
    paths = [write_session(cfg.sessions_dir, f"s{i}", seed=i) for i in range(2)]
    if with_model:
        save_model(train_model(load_sessions(paths, cfg), "lda", cfg), cfg.models_dir)
    page = ExportPage(cfg, PALETTE)
    page.show()
    return cfg, page


def test_export_page_without_model(app: QApplication, tmp_path: Path) -> None:
    _cfg, page = _export_setup(tmp_path, with_model=False)
    assert page.model is None
    assert not page._export_btn.isEnabled() and not page._parity_btn.isEnabled()
    assert page.export() == []
    assert page._preview.toPlainText() == ""


def test_export_page_writes_files(app: QApplication, tmp_path: Path) -> None:
    cfg, page = _export_setup(tmp_path)
    assert page.model is not None and page._export_btn.isEnabled()
    assert "#define A2M_N_CLASSES" in page._preview.toPlainText()
    written = page.export()
    assert sorted(p.name for p in written) == ["a2m_emg.c", "a2m_emg.h", "a2m_model.h"]
    assert all(p.parent == cfg.export_dir for p in written)
    assert "3 fichiers" in page._export_text.text()
    page.reload_model()
    assert "Dernier export" in page._export_text.text()


def test_export_page_parity(app: QApplication, tmp_path: Path) -> None:
    from a2m.core.export_c import find_c_compiler

    if find_c_compiler() is None:
        pytest.skip("aucun compilateur C trouvé")
    _cfg, page = _export_setup(tmp_path)
    assert page._parity_btn.isEnabled()
    assert page.check_parity()
    assert not page._parity_btn.isEnabled()
    _pump_until(lambda: not page.is_checking and page._parity_btn.isEnabled(), timeout=60.0)
    for precision in ("float", "double"):
        assert page._pills[precision].text() in ("Identique", "Conforme"), page._details[
            precision
        ].text()
        assert "fenêtres de même classe" in page._details[precision].text()
    page.reload_model()  # même modèle : les résultats restent affichés
    assert page._pills["double"].text() == "Identique"
    page.shutdown()


# --------------------------------------------------------------------------
# « i » explicatifs
# --------------------------------------------------------------------------


def test_info_tips_explain_notions(window: MainWindow) -> None:
    """Signal live et Entraînement expliquent leurs notions techniques au survol."""
    from a2m.ui.widgets.info_tip import InfoTip, tip_html

    def titles(key: str) -> set[str]:
        return {tip.title for tip in window.pages[key].findChildren(InfoTip)}

    live = titles("live")
    assert {"Filtre passe-bande", "Notch secteur (coupe-bande)", "Spectre (FFT)"} <= live
    training = titles("training")
    assert {
        "Précision LOSO (validation par session)",
        "Précision équilibrée",
        "Classifieur : LDA ou SVM linéaire",
    } <= training
    tips = window.pages["live"].findChildren(InfoTip)
    bandpass = next(t for t in tips if t.title == "Filtre passe-bande")
    assert "20 et 450 Hz" in bandpass.toolTip()  # valeurs tirées de la configuration
    page = window.pages["training"]
    assert "LDA" in page._classifier._buttons["lda"].toolTip()
    assert "marge" in page._classifier._buttons["svm"].toolTip()
    assert tip_html("a < b", "x & y\n\nz") == (
        "<p><b>a &lt; b</b></p><p style='margin-top:6px'>x &amp; y</p>"
        "<p style='margin-top:6px'>z</p>"
    )


# --------------------------------------------------------------------------
# Recherche du hub MuscleBIT (Paramètres)
# --------------------------------------------------------------------------


def _search(page: SettingsPage, devices: list[tuple[str, str]] | Exception) -> None:
    """Lance la recherche avec un résultat imposé et attend sa fin."""

    def fake(_plux_dir: Path) -> list[tuple[str, str]]:
        if isinstance(devices, Exception):
            raise devices
        return devices

    page.search_devices = fake
    assert page.start_search()
    _pump_until(lambda: not page.is_searching and page._search_btn.isEnabled(), timeout=5.0)


def test_search_saves_new_address(settings_page: SettingsPage, tmp_path: Path) -> None:
    import json

    page = settings_page
    page.set_value("vote_size", 7)  # modification en cours, non enregistrée
    _search(page, [("BTH98:D3:11:FE:39:8F", "MuscleBIT")])
    saved = json.loads((tmp_path / "settings.json").read_text(encoding="utf-8"))["settings"]
    assert saved["muscle_bit_address"] == "BTH98:D3:11:FE:39:8F"
    assert "vote_size" not in saved  # les autres modifications restent à enregistrer
    assert page.is_dirty and page.edited.vote_size == 7
    assert page._editors["muscle_bit_address"].text() == "BTH98:D3:11:FE:39:8F"
    assert page._running.muscle_bit_address == "BTH98:D3:11:FE:39:8F"  # sans redémarrer
    assert not page.needs_restart
    assert "Nouvelle adresse enregistrée" in page._search_status.text()

    _search(page, [("BTH98:D3:11:FE:39:8F", "MuscleBIT")])
    assert "déjà enregistrée" in page._search_status.text()


def test_search_without_device_or_with_error(settings_page: SettingsPage, tmp_path: Path) -> None:
    page = settings_page
    _search(page, [])
    assert "Aucun hub trouvé" in page._search_status.text()
    assert not (tmp_path / "settings.json").exists()
    _search(page, RuntimeError("Module PLUX introuvable"))
    assert "Module PLUX introuvable" in page._search_status.text()
    assert page._search_btn.text() == "Rechercher"


def test_search_several_devices_asks(
    settings_page: SettingsPage, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = settings_page
    devices = [("BTH00:07:80:00:00:01", "MuscleBIT"), ("BTH00:07:80:00:00:02", "MuscleBIT")]
    asked: list[list[tuple[str, str]]] = []
    monkeypatch.setattr(page, "choose_device", lambda d: asked.append(d) or d[1][0])
    _search(page, devices)
    assert asked == [devices]
    assert page._saved.muscle_bit_address == "BTH00:07:80:00:00:02"
    monkeypatch.setattr(page, "choose_device", lambda d: None)
    _search(page, devices)
    assert "annulée" in page._search_status.text()
    assert page._saved.muscle_bit_address == "BTH00:07:80:00:00:02"
