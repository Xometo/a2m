"""Fenêtre principale : barre latérale de navigation et pile de pages."""

import sys
from pathlib import Path

from PyQt6.QtCore import QProcess, Qt, QTimer
from PyQt6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.settings_store import SETTINGS_PATH
from a2m.ui.acquisition_controller import AcquisitionController, AcquisitionStats, SourceInfo
from a2m.ui.branding import APP_DISPLAY_NAME, APP_USER_MODEL_ID, app_icon, ico_path
from a2m.ui.formatting import fmt_float, fmt_hz, fmt_int
from a2m.ui.pages.base import Page
from a2m.ui.pages.dashboard import DashboardPage
from a2m.ui.pages.export import ExportPage
from a2m.ui.pages.live import LivePage
from a2m.ui.pages.mapping import MappingPage
from a2m.ui.pages.placeholder import PlaceholderPage
from a2m.ui.pages.prediction import PredictionPage
from a2m.ui.pages.record import RecordPage
from a2m.ui.pages.sessions import SessionsPage
from a2m.ui.pages.settings import SettingsPage
from a2m.ui.pages.training import TrainingPage
from a2m.ui.theme.palette import PALETTE, Palette
from a2m.ui.widgets.sidebar import NavItem, Sidebar
from a2m.ui.window_chrome import apply_title_bar_colors, set_taskbar_identity

NAV_ITEMS: list[NavItem] = [
    NavItem("dashboard", "Tableau de bord", "dashboard"),
    NavItem("live", "Signal live", "live"),
    NavItem("record", "Enregistrement", "record"),
    NavItem("sessions", "Sessions", "sessions"),
    NavItem("training", "Entraînement", "training"),
    NavItem("prediction", "Prédiction live", "prediction"),
    NavItem("mapping", "Mapping doigts", "mapping"),
    NavItem("export", "Export C", "export"),
    NavItem("settings", "Paramètres", "settings"),
]

# Pages pas encore implémentées : (description, étape de la feuille de route)
_PLACEHOLDERS: dict[str, tuple[str, str]] = {}


class MainWindow(QMainWindow):
    """Fenêtre principale de l'application A2M.

    Possède le contrôleur d'acquisition (un seul thread, partagé par les
    pages) et relaie les changements de thème à chaque page.
    """

    def __init__(
        self,
        config: Config,
        palette: Palette = PALETTE,
        settings_path: Path = SETTINGS_PATH,
        settings_warnings: list[str] | None = None,
    ) -> None:
        super().__init__()
        self._cfg = config
        self._palette = palette
        self.controller = AcquisitionController(config, self)

        self.setWindowTitle("A2M — Banc d'essai EMG")
        self.setWindowIcon(app_icon())
        apply_title_bar_colors(self, palette)
        self._taskbar_identity_set = False
        self.resize(1280, 820)
        self.setMinimumSize(1000, 640)

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.sidebar = Sidebar(NAV_ITEMS)
        self.stack = QStackedWidget()
        layout.addWidget(self.sidebar)
        layout.addWidget(self.stack, stretch=1)
        self.setCentralWidget(root)

        self.pages: dict[str, Page] = {}
        dashboard = DashboardPage(config, self.controller, palette)
        dashboard.navigate_requested.connect(self.show_page)
        self._add_page("dashboard", dashboard)
        self._add_page("live", LivePage(config, self.controller, palette))
        self._add_page("record", RecordPage(config, self.controller, palette))
        sessions = SessionsPage(config, palette)
        sessions.replay_requested.connect(self.replay_session)
        sessions.new_session_requested.connect(lambda: self.show_page("record"))
        self._add_page("sessions", sessions)
        self._add_page("training", TrainingPage(config, palette))
        prediction = PredictionPage(config, self.controller, palette)
        prediction.navigate_requested.connect(self.show_page)
        self._add_page("prediction", prediction)
        self._add_page("mapping", MappingPage(config, palette))
        self._add_page("export", ExportPage(config, palette))
        settings = SettingsPage(config, palette, settings_path, settings_warnings)
        settings.restart_requested.connect(self.restart_application)
        self._add_page("settings", settings)
        for item in NAV_ITEMS:
            if item.key in _PLACEHOLDERS:
                description, step = _PLACEHOLDERS[item.key]
                self._add_page(item.key, PlaceholderPage(item.label, description, step))

        self.sidebar.page_selected.connect(self.show_page)
        self.controller.started.connect(self._on_started)
        self.controller.stopped.connect(self._on_stopped)
        self.controller.stats_updated.connect(self._on_stats)
        self.controller.failed.connect(self._on_failed)
        self.controller.connected.connect(self._on_connected)
        self._last_error: str | None = None

        self._apply_palette(palette)
        self.show_page("dashboard")

    def _add_page(self, key: str, page: Page) -> None:
        self.pages[key] = page
        self.stack.addWidget(page)

    def show_page(self, key: str) -> None:
        """Affiche la page `key` et synchronise la barre latérale."""
        self.stack.setCurrentWidget(self.pages[key])
        self.sidebar.set_current(key)

    def replay_session(self, csv_path: Path) -> None:
        """Rejoue une session dans la page Signal live (arrête l'acquisition en cours)."""
        if self.controller.is_running:
            self.controller.stop()
        live = self.pages["live"]
        assert isinstance(live, LivePage)
        self.show_page("live")
        live.start_replay(csv_path)

    def restart_application(self) -> None:
        """Relance l'application (nouveaux réglages) : nouveau processus, puis fermeture."""
        self.close()
        QProcess.startDetached(sys.executable, ["-m", "a2m"], str(Path.cwd()))
        QApplication.quit()

    def current_page_key(self) -> str:
        """Clé de la page affichée."""
        current = self.stack.currentWidget()
        return next(key for key, page in self.pages.items() if page is current)

    # ------------------------------------------------------------------

    def _apply_palette(self, palette: Palette) -> None:
        self.sidebar.apply_palette(palette)
        for page in self.pages.values():
            page.apply_palette(palette)

    def _on_started(self, info: SourceInfo) -> None:
        self.sidebar.set_source_status(
            "Connexion…", "neutral", f"{info.label} · démarrage de la source (jusqu'à ~20 s)"
        )

    def _on_connected(self) -> None:
        info = self.controller.source_info
        if info is not None:
            self.sidebar.set_source_status(
                "Acquisition en cours",
                "ok",
                f"{info.label} · {info.n_channels} voies · {fmt_float(info.fs, 0)} Hz",
            )

    def _on_stopped(self) -> None:
        if self._last_error is not None:
            self.sidebar.set_source_status("Erreur", "error", self._last_error)
            self._last_error = None
        else:
            self.sidebar.set_source_status("Arrêtée", "neutral", "Aucune source active")

    def _on_failed(self, message: str) -> None:
        """Erreur de la source : état de la barre latérale et boîte non modale."""
        self._last_error = message
        box = QMessageBox(QMessageBox.Icon.Warning, "Acquisition interrompue", message, parent=self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def _on_stats(self, stats: AcquisitionStats) -> None:
        info = self.controller.source_info
        if info is not None:
            detail = f"{info.label} · {info.n_channels} voies · {fmt_hz(stats.measured_fs, 0)}"
            if stats.lost_samples:
                detail += f" · {fmt_int(stats.lost_samples)} perdus"
            self.sidebar.set_source_status(
                "Acquisition en cours", "warn" if stats.lost_samples else "ok", detail
            )

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Au premier affichage, identité Windows de la fenêtre (icône de la barre des tâches).

        Posée avant l'affichage, elle est ignorée quand Python vient du Microsoft Store.
        """
        super().showEvent(event)
        if not self._taskbar_identity_set:
            self._taskbar_identity_set = True
            QTimer.singleShot(0, self._apply_taskbar_identity)

    def _apply_taskbar_identity(self) -> None:
        """Identité Windows de la fenêtre, avec l'icône .ico de la barre des tâches."""
        ico = ico_path()
        set_taskbar_identity(
            self,
            APP_USER_MODEL_ID,
            icon_path=str(ico) if ico else None,
            display_name=APP_DISPLAY_NAME,
            relaunch_command=f'"{sys.executable}" -m a2m',
        )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """Arrête l'acquisition et les chargements en cours avant de fermer la fenêtre."""
        self.controller.stop()
        for page in self.pages.values():
            if isinstance(
                page,
                DashboardPage | MappingPage | PredictionPage | ExportPage | SettingsPage,
            ):
                page.shutdown()
        super().closeEvent(event)
