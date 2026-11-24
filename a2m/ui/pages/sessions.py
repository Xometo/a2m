"""Page « Sessions » : bibliothèque des enregistrements, détails, notes, rejeu."""

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.sessions import (
    SessionDetails,
    SessionSummary,
    delete_session,
    list_sessions,
    load_details,
    update_notes,
)
from a2m.ui.formatting import fmt_date, fmt_float, fmt_int, fmt_seconds
from a2m.ui.gestures import gesture_name
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.status_pill import StatusPill

LIST_COLUMNS = ("Date", "Durée", "Gestes", "Source")
SIGNAL_HEIGHT = 300  # px : laisse voir les cartes Gestes et Qualité sans défiler
MIN_LABEL_FRACTION = 0.08  # zone de geste nommée si ≥ 8 % de la durée affichée


def _stat(label: str) -> tuple[QVBoxLayout, QLabel]:
    cell = QVBoxLayout()
    cell.setSpacing(2)
    name = QLabel(label)
    name.setObjectName("StatLabel")
    value = QLabel("—")
    value.setObjectName("StatValueSmall")
    cell.addWidget(name)
    cell.addWidget(value)
    return cell, value


def _readonly_table(columns: tuple[str, ...]) -> QTableWidget:
    table = QTableWidget(0, len(columns))
    table.setHorizontalHeaderLabels(list(columns))
    table.verticalHeader().setVisible(False)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setShowGrid(False)
    table.horizontalHeader().setHighlightSections(False)
    table.verticalHeader().setDefaultSectionSize(34)
    return table


class SessionsPage(Page):
    """Liste des sessions de `Config.sessions_dir` et fiche de la session choisie."""

    replay_requested = pyqtSignal(object)  # Path du CSV
    new_session_requested = pyqtSignal()

    def __init__(self, config: Config, palette: Palette, parent: QWidget | None = None) -> None:
        super().__init__("Sessions", "Enregistrements étiquetés et leur qualité", parent)
        self._cfg = config
        self._palette = palette
        self._sessions: list[SessionSummary] = []
        self._details: SessionDetails | None = None
        self._overlays: list[tuple[pg.PlotItem, pg.GraphicsObject]] = []

        self._build_actions()
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_empty_state())
        self._stack.addWidget(self._build_library())
        self.content.addWidget(self._stack, stretch=1)
        self.apply_palette(palette)
        # La liste est lue à l'affichage de la page (showEvent), pas au démarrage.

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def _build_actions(self) -> None:
        self._count_label = QLabel()
        self._count_label.setObjectName("Muted")
        self.actions.addWidget(self._count_label)
        folder_btn = QPushButton("Ouvrir le dossier")
        folder_btn.clicked.connect(self.open_folder)
        self.actions.addWidget(folder_btn)
        refresh_btn = QPushButton("Actualiser")
        refresh_btn.clicked.connect(self.refresh)
        self.actions.addWidget(refresh_btn)

    def _build_empty_state(self) -> QWidget:
        card = Card()
        card.body.addStretch()
        title = QLabel("Aucune session enregistrée")
        title.setObjectName("CardTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card.body.addWidget(title)
        text = QLabel(
            "Les séances de la page Enregistrement apparaissent ici, avec leur qualité "
            "et la répartition des gestes."
        )
        text.setObjectName("Placeholder")
        text.setWordWrap(True)
        text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card.body.addWidget(text)
        row = QHBoxLayout()
        row.addStretch()
        btn = QPushButton("Nouvelle session")
        btn.setObjectName("Primary")
        btn.clicked.connect(self.new_session_requested)
        row.addWidget(btn)
        row.addStretch()
        card.body.addLayout(row)
        card.body.addStretch()
        return card

    def _build_library(self) -> QWidget:
        widget = QWidget()
        row = QHBoxLayout(widget)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)

        list_card = Card("Enregistrements")
        self._list = _readonly_table(LIST_COLUMNS)
        header = self._list.horizontalHeader()
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, len(LIST_COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self._list.currentCellChanged.connect(self._on_current_changed)
        list_card.body.addWidget(self._list, stretch=1)
        list_card.setFixedWidth(440)
        row.addWidget(list_card)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        detail = QWidget()
        column = QVBoxLayout(detail)
        column.setContentsMargins(0, 0, 4, 0)
        column.setSpacing(16)
        column.addWidget(self._build_header_card())
        column.addWidget(self._build_signal_card())
        pair = QHBoxLayout()
        pair.setSpacing(16)
        pair.addWidget(self._build_gestures_card(), stretch=1)
        pair.addWidget(self._build_quality_card(), stretch=1)
        column.addLayout(pair)
        column.addWidget(self._build_notes_card())
        column.addStretch()
        scroll.setWidget(detail)
        row.addWidget(scroll, stretch=1)
        return widget

    def _build_header_card(self) -> Card:
        card = Card()
        top = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        self._title = QLabel()
        self._title.setObjectName("CardTitle")
        self._subtitle = QLabel()
        self._subtitle.setObjectName("Muted")
        titles.addWidget(self._title)
        titles.addWidget(self._subtitle)
        top.addLayout(titles)
        top.addStretch()
        self._state_pill = StatusPill()
        top.addWidget(self._state_pill, alignment=Qt.AlignmentFlag.AlignTop)
        self._replay_btn = QPushButton("Rejouer dans Signal live")
        self._replay_btn.setObjectName("Primary")
        self._replay_btn.clicked.connect(self._on_replay)
        top.addWidget(self._replay_btn, alignment=Qt.AlignmentFlag.AlignTop)
        self._delete_btn = QPushButton("Supprimer")
        self._delete_btn.setObjectName("Danger")
        self._delete_btn.clicked.connect(self._confirm_delete)
        top.addWidget(self._delete_btn, alignment=Qt.AlignmentFlag.AlignTop)
        card.body.addLayout(top)

        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        self._stats: dict[str, QLabel] = {}
        for col, (key, label) in enumerate(
            [
                ("duration", "Durée"),
                ("samples", "Échantillons"),
                ("fs", "Fréquence"),
                ("valid", "Part valide"),
            ]
        ):
            cell, value = _stat(label)
            grid.addLayout(cell, 0, col)
            self._stats[key] = value
        card.body.addLayout(grid)
        self._warning_label = QLabel()
        self._warning_label.setWordWrap(True)
        self._warning_label.setObjectName("Muted")
        card.body.addWidget(self._warning_label)
        return card

    def _build_signal_card(self) -> Card:
        card = Card("Signal", object_name="PlotCard")
        hint = QLabel("Gestes surlignés")
        hint.setObjectName("Muted")
        card.header.addWidget(hint)
        self._glw = pg.GraphicsLayoutWidget()
        self._glw.setFixedHeight(SIGNAL_HEIGHT)
        self._plots: list[pg.PlotItem] = []
        self._curves: list[pg.PlotDataItem] = []
        ref = None
        for i in range(self._cfg.n_channels):
            plot: pg.PlotItem = self._glw.addPlot(row=i, col=0)
            plot.setMouseEnabled(x=True, y=False)
            plot.hideButtons()
            plot.setDownsampling(auto=True, mode="peak")
            plot.setClipToView(True)
            plot.getAxis("left").setStyle(showValues=False)
            plot.getAxis("left").setWidth(34)
            plot.getAxis("bottom").setStyle(showValues=(i == self._cfg.n_channels - 1))
            if ref is not None:
                plot.setXLink(ref)
            else:
                ref = plot
            self._plots.append(plot)
            self._curves.append(plot.plot())
        card.body.addWidget(self._glw)
        return card

    def _build_gestures_card(self) -> Card:
        card = Card("Gestes")
        self._gestures = _readonly_table(("Geste", "Répétitions", "Durée valide"))
        self._gestures.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self._gestures.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._gestures.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        card.body.addWidget(self._gestures)
        return card

    def _build_quality_card(self) -> Card:
        card = Card("Qualité des voies")
        self._quality_grid = QGridLayout()
        self._quality_grid.setHorizontalSpacing(16)
        self._quality_grid.setVerticalSpacing(10)
        self._quality_rows: list[tuple[QLabel, QLabel, StatusPill]] = []
        for i in range(self._cfg.n_channels):
            name, rms, pill = QLabel(), QLabel(), StatusPill()
            rms.setObjectName("Mono")
            self._quality_grid.addWidget(name, i, 0)
            self._quality_grid.addWidget(rms, i, 1)
            self._quality_grid.addWidget(pill, i, 2, alignment=Qt.AlignmentFlag.AlignRight)
            self._quality_rows.append((name, rms, pill))
        self._quality_grid.setColumnStretch(1, 1)
        card.body.addLayout(self._quality_grid)
        hint = QLabel("RMS sur les échantillons valides, signal centré.")
        hint.setObjectName("Muted")
        card.body.addWidget(hint)
        card.body.addStretch()
        return card

    def _build_notes_card(self) -> Card:
        card = Card("Placement des électrodes")
        self._notes = QPlainTextEdit()
        self._notes.setFixedHeight(90)
        self._notes.setPlaceholderText("Aucune note pour cette session.")
        self._notes.textChanged.connect(self._on_notes_changed)
        card.body.addWidget(self._notes)
        row = QHBoxLayout()
        self._notes_status = QLabel()
        self._notes_status.setObjectName("Muted")
        row.addWidget(self._notes_status)
        row.addStretch()
        self._save_notes_btn = QPushButton("Enregistrer les notes")
        self._save_notes_btn.clicked.connect(self.save_notes)
        row.addWidget(self._save_notes_btn)
        card.body.addLayout(row)
        return card

    # ------------------------------------------------------------------
    # Thème
    # ------------------------------------------------------------------

    def apply_palette(self, palette: Palette) -> None:
        """Couleurs du graphe et des zones de gestes."""
        self._palette = palette
        self._glw.setBackground(palette.plot_bg)
        axis_pen = pg.mkPen(palette.border_strong)
        text_pen = pg.mkPen(palette.text_faint)
        for i, (plot, curve) in enumerate(zip(self._plots, self._curves)):
            for name in ("left", "bottom"):
                plot.getAxis(name).setPen(axis_pen)
                plot.getAxis(name).setTextPen(text_pen)
            curve.setPen(pg.mkPen(palette.channel_color(i), width=1))
        if self._details is not None:
            self._draw_segments(self._details)

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------

    @property
    def sessions(self) -> list[SessionSummary]:
        """Sessions listées (plus récente en premier)."""
        return list(self._sessions)

    @property
    def details(self) -> SessionDetails | None:
        """Détails de la session sélectionnée."""
        return self._details

    def refresh(self) -> None:
        """Relit le dossier ; garde la sélection si la session existe encore."""
        current = self._details.summary.session_id if self._details else None
        self._sessions = list_sessions(self._cfg.sessions_dir)
        n = len(self._sessions)
        self._count_label.setText(f"{n} session{'s' if n > 1 else ''}" if n else "")
        self._stack.setCurrentIndex(1 if n else 0)
        self._list.blockSignals(True)
        self._list.setRowCount(n)
        for r, s in enumerate(self._sessions):
            gestures = len(s.gestures)
            cells = (
                fmt_date(s.created_at),
                fmt_seconds(s.duration_s),
                f"{gestures} × {s.reps}" if gestures and s.reps else "—",
                s.source or "—",
            )
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setForeground(pg.mkColor(self._palette.text_muted))
                self._list.setItem(r, c, item)
        self._list.blockSignals(False)
        ids = [s.session_id for s in self._sessions]
        if n:
            self.select_session(current if current in ids else ids[0])
        else:
            self._details = None

    def select_session(self, session_id: str) -> None:
        """Sélectionne une session et affiche ses détails."""
        row = [s.session_id for s in self._sessions].index(session_id)
        self._list.blockSignals(True)
        self._list.selectRow(row)
        self._list.blockSignals(False)
        self._show(self._sessions[row])

    def save_notes(self) -> bool:
        """Enregistre les notes de la session sélectionnée dans son JSON."""
        if self._details is None:
            return False
        try:
            summary = update_notes(self._details.summary, self._notes.toPlainText())
        except (OSError, ValueError) as exc:
            self._notes_status.setText(f"Échec : {exc}")
            return False
        self._details.summary = summary
        self._sessions = [
            summary if s.session_id == summary.session_id else s for s in self._sessions
        ]
        self._notes_status.setText("Notes enregistrées")
        self._save_notes_btn.setEnabled(False)
        return True

    def delete_selected(self) -> bool:
        """Supprime la session sélectionnée (sans confirmation : voir `_confirm_delete`)."""
        if self._details is None:
            return False
        try:
            delete_session(self._details.summary)
        except OSError as exc:
            QMessageBox.warning(self, "Suppression impossible", str(exc))
            return False
        self._details = None
        self.refresh()
        return True

    def open_folder(self) -> None:
        """Ouvre le dossier des sessions dans l'explorateur."""
        directory = Path(self._cfg.sessions_dir).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Relit le dossier à chaque affichage (nouvelles séances, fichiers supprimés)."""
        super().showEvent(event)
        self.refresh()

    # ------------------------------------------------------------------
    # Affichage d'une session
    # ------------------------------------------------------------------

    def _on_current_changed(self, row: int, *_: int) -> None:
        if 0 <= row < len(self._sessions):
            self._show(self._sessions[row])

    def _show(self, summary: SessionSummary) -> None:
        if self._details is not None and self._details.summary.csv_path == summary.csv_path:
            return
        self._title.setText(fmt_date(summary.created_at))
        self._subtitle.setText(f"{summary.session_id} · {summary.source or 'source inconnue'}")
        try:
            details = load_details(summary)
        except (OSError, ValueError) as exc:
            self._details = None
            self._state_pill.set_state("Illisible", "error")
            self._warning_label.setText(str(exc))
            self._replay_btn.setEnabled(False)
            for value in self._stats.values():
                value.setText("—")
            for curve in self._curves:
                curve.clear()
            return
        self._details = details
        self._replay_btn.setEnabled(True)
        self._fill_header(details)
        self._fill_signal(details)
        self._fill_gestures(details)
        self._fill_quality(details)
        self._notes.blockSignals(True)
        self._notes.setPlainText(summary.notes)
        self._notes.blockSignals(False)
        self._notes_status.setText("")
        self._save_notes_btn.setEnabled(False)

    def _fill_header(self, d: SessionDetails) -> None:
        self._stats["duration"].setText(fmt_seconds(d.duration_s))
        self._stats["samples"].setText(fmt_int(d.n_samples))
        self._stats["fs"].setText(f"{fmt_float(d.fs, 0)} Hz")
        self._stats["valid"].setText(f"{fmt_float(100 * d.valid_fraction, 0)} %")
        warnings = d.warnings()
        if d.summary.metadata_error:
            warnings.insert(0, f"Fichier JSON : {d.summary.metadata_error}")
        if warnings:
            self._state_pill.set_state("À vérifier", "warn")
            self._warning_label.setText(" · ".join(warnings))
        else:
            self._state_pill.set_state("Bonne qualité", "ok")
            self._warning_label.setText("Aucun problème détecté.")

    def _fill_signal(self, d: SessionDetails) -> None:
        for i, curve in enumerate(self._curves):
            if i < d.data.shape[1]:
                curve.setData(d.time, d.data[:, i])
            else:
                curve.clear()
        for plot in self._plots:
            plot.setXRange(0.0, float(d.time[-1]) if len(d.time) else 1.0, padding=0)
            plot.enableAutoRange(axis="y", enable=True)
        self._draw_segments(d)

    def _draw_segments(self, d: SessionDetails) -> None:
        """Surligne les gestes (hors repos) ; nom de chaque geste à sa 1re apparition.

        Les noms ne sont écrits que si les zones sont assez larges pour être lus
        (séance courte) ; sinon la carte « Gestes » donne la répartition.
        """
        for plot, item in self._overlays:
            plot.removeItem(item)
        self._overlays.clear()
        brush = pg.mkBrush(self._palette.accent_soft)
        named: set[str] = set()
        total = float(d.time[-1] - d.time[0]) if len(d.time) > 1 else 0.0
        for seg in d.segments:
            if seg.label == self._cfg.rest_label:
                continue
            for plot in self._plots:
                region = pg.LinearRegionItem(
                    values=(seg.start_s, seg.end_s), movable=False, brush=brush
                )
                region.setZValue(-10)
                for line in region.lines:
                    line.setPen(pg.mkPen(None))
                plot.addItem(region)
                self._overlays.append((plot, region))
            if seg.label in named or (seg.end_s - seg.start_s) < MIN_LABEL_FRACTION * total:
                continue
            named.add(seg.label)
            label = pg.TextItem(
                gesture_name(seg.label), color=self._palette.text_faint, anchor=(0, 0)
            )
            self._plots[0].addItem(label)
            label.setPos(seg.start_s, float(np.max(d.data[:, 0])) if len(d.data) else 0.0)
            self._overlays.append((self._plots[0], label))

    def _fill_gestures(self, d: SessionDetails) -> None:
        rows = [s for s in d.labels if s.label != self._cfg.rest_label] + [
            s for s in d.labels if s.label == self._cfg.rest_label
        ]
        self._gestures.setRowCount(len(rows))
        for r, s in enumerate(rows):
            reps = str(s.n_reps) if s.label != self._cfg.rest_label else "—"
            for c, text in enumerate((gesture_name(s.label), reps, f"{fmt_float(s.valid_s, 1)} s")):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self._gestures.setItem(r, c, item)
        header_h = self._gestures.horizontalHeader().sizeHint().height()
        self._gestures.setFixedHeight(header_h + 34 * len(rows) + 2 * self._gestures.frameWidth())

    def _fill_quality(self, d: SessionDetails) -> None:
        for i, (name, rms, pill) in enumerate(self._quality_rows):
            visible = i < len(d.channels)
            for w in (name, rms, pill):
                w.setVisible(visible)
            if not visible:
                continue
            c = d.channels[i]
            name.setText(c.name)
            rms.setText(f"RMS {fmt_float(c.rms, 3)}")
            if c.flat:
                pill.set_state("Plat", "error")
            elif c.weak:
                pill.set_state("Faible", "warn")
            else:
                pill.set_state("OK", "ok")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _on_notes_changed(self) -> None:
        if self._details is not None:
            changed = self._notes.toPlainText().strip() != self._details.summary.notes
            self._save_notes_btn.setEnabled(changed)
            self._notes_status.setText("Modifications non enregistrées" if changed else "")

    def _on_replay(self) -> None:
        if self._details is not None:
            self.replay_requested.emit(self._details.summary.csv_path)

    def _confirm_delete(self) -> None:
        if self._details is None:
            return
        summary = self._details.summary
        answer = QMessageBox.question(
            self,
            "Supprimer la session",
            f"Supprimer définitivement la session du {fmt_date(summary.created_at)} "
            f"({summary.session_id}) ? Le CSV et ses métadonnées seront effacés.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.delete_selected()
