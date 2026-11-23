"""Fenêtre principale : barre latérale de navigation et pile de pages."""

from PyQt6.QtWidgets import QHBoxLayout, QMainWindow, QStackedWidget, QWidget

from a2m.core.config import Config
from a2m.ui.acquisition_controller import AcquisitionController, AcquisitionStats, SourceInfo
from a2m.ui.formatting import fmt_float, fmt_hz
from a2m.ui.pages.base import Page
from a2m.ui.pages.dashboard import DashboardPage
from a2m.ui.pages.live import LivePage
from a2m.ui.pages.placeholder import PlaceholderPage
from a2m.ui.theme.manager import ThemeManager
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.sidebar import NavItem, Sidebar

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
_PLACEHOLDERS: dict[str, tuple[str, str]] = {
    "record": (
        "Protocole d'enregistrement guidé : geste demandé en grand, compte à rebours, "
        "progression des répétitions, écriture du CSV et de ses métadonnées.",
        "5",
    ),
    "sessions": (
        "Bibliothèque des sessions enregistrées : filtres par date et par geste, notes de "
        "placement des électrodes, rejeu et qualité d'acquisition.",
        "5",
    ),
    "training": (
        "Extraction des features (RMS, MAV, ZC, WL), entraînement LDA / SVM linéaire, "
        "validation leave-one-session-out, matrice de confusion et historique des modèles.",
        "6",
    ),
    "prediction": (
        "Prédiction en direct avec lissage par vote majoritaire et main virtuelle 3D.",
        "7",
    ),
    "mapping": ("Éditeur geste → mouvement des cinq doigts, enregistré en JSON.", "8"),
    "export": ("Génération du fichier .h du modèle et test de parité Python / C.", "9"),
    "settings": (
        "Édition de la configuration : fréquence, fenêtrage, bandes de filtre, canaux, thème.",
        "à définir",
    ),
}


class MainWindow(QMainWindow):
    """Fenêtre principale de l'application A2M.

    Possède le contrôleur d'acquisition (un seul thread, partagé par les
    pages) et relaie les changements de thème à chaque page.
    """

    def __init__(self, config: Config, theme: ThemeManager) -> None:
        super().__init__()
        self._cfg = config
        self._theme = theme
        self.controller = AcquisitionController(config, self)

        self.setWindowTitle("A2M — Banc d'essai EMG")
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
        dashboard = DashboardPage(config, self.controller)
        dashboard.navigate_requested.connect(self.show_page)
        self._add_page("dashboard", dashboard)
        self._add_page("live", LivePage(config, self.controller, theme.palette))
        for item in NAV_ITEMS:
            if item.key in _PLACEHOLDERS:
                description, step = _PLACEHOLDERS[item.key]
                self._add_page(item.key, PlaceholderPage(item.label, description, step))

        self.sidebar.page_selected.connect(self.show_page)
        self.sidebar.theme_toggle_requested.connect(theme.toggle)
        theme.palette_changed.connect(self._on_palette_changed)
        self.controller.started.connect(self._on_started)
        self.controller.stopped.connect(self._on_stopped)
        self.controller.stats_updated.connect(self._on_stats)

        self._on_palette_changed(theme.palette)
        self.show_page("dashboard")

    def _add_page(self, key: str, page: Page) -> None:
        self.pages[key] = page
        self.stack.addWidget(page)

    def show_page(self, key: str) -> None:
        """Affiche la page `key` et synchronise la barre latérale."""
        self.stack.setCurrentWidget(self.pages[key])
        self.sidebar.set_current(key)

    def current_page_key(self) -> str:
        """Clé de la page affichée."""
        current = self.stack.currentWidget()
        return next(key for key, page in self.pages.items() if page is current)

    # ------------------------------------------------------------------

    def _on_palette_changed(self, palette: Palette) -> None:
        self.sidebar.apply_palette(palette)
        for page in self.pages.values():
            page.apply_palette(palette)

    def _on_started(self, info: SourceInfo) -> None:
        self.sidebar.set_source_status(
            "Acquisition en cours",
            "ok",
            f"{info.label} · {info.n_channels} voies · {fmt_float(info.fs, 0)} Hz",
        )

    def _on_stopped(self) -> None:
        self.sidebar.set_source_status("Arrêtée", "neutral", "Aucune source active")

    def _on_stats(self, stats: AcquisitionStats) -> None:
        info = self.controller.source_info
        if info is not None:
            self.sidebar.set_source_status(
                "Acquisition en cours",
                "ok",
                f"{info.label} · {info.n_channels} voies · {fmt_hz(stats.measured_fs, 0)}",
            )

    def closeEvent(self, event) -> None:  # type: ignore[override]
        """Arrête l'acquisition avant de fermer la fenêtre."""
        self.controller.stop()
        super().closeEvent(event)
