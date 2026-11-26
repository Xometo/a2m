"""Page « Export C » : modèle actif en fichiers C pour l'ESP32, et test de parité Python / C."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt6.QtCore import QThread, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QWidget,
)

from a2m.core.config import Config
from a2m.core.export_c import (
    LIBRARY_FILES,
    MODEL_HEADER,
    PRECISIONS,
    ExportError,
    ParityReport,
    check_parity,
    export_model,
    find_c_compiler,
    render_model_header,
)
from a2m.core.ml import CLASSIFIERS, LinearModel, active_model_path
from a2m.ui.formatting import fmt_date
from a2m.ui.gestures import gesture_name
from a2m.ui.pages.base import Page
from a2m.ui.theme.palette import Palette
from a2m.ui.widgets.card import Card
from a2m.ui.widgets.status_pill import StatusPill

PRECISION_LABELS = {
    "float": ("Float (ESP32)", "simple précision, ce que calculera la carte"),
    "double": ("Double", "doit reproduire Python à l'identique"),
}


def _parse(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def parity_session(model: LinearModel, sessions_dir: Path) -> Path | None:
    """Session d'entraînement la plus récente encore présente (signal de test de la parité)."""
    for session_id in sorted(model.sessions, reverse=True):
        path = Path(sessions_dir) / f"{session_id}.csv"
        if path.exists():
            return path
    return None


class ParityWorker(QThread):
    """Compile et compare en float puis en double, hors du thread principal."""

    report_ready = pyqtSignal(object)  # ParityReport
    failed = pyqtSignal(str)

    def __init__(self, model: LinearModel, csv_path: Path, compiler: str) -> None:
        super().__init__()
        self._model = model
        self._path = csv_path
        self._compiler = compiler

    def run(self) -> None:
        """Lit la session puis lance un test par précision ; toute erreur passe par `failed`."""
        try:
            raw = pd.read_csv(self._path, usecols=self._model.channel_names)
            signal = raw[self._model.channel_names].to_numpy(dtype=np.float64)
            for precision in PRECISIONS:
                self.report_ready.emit(check_parity(self._model, signal, precision, self._compiler))
        except (ExportError, OSError, ValueError, KeyError) as exc:
            self.failed.emit(str(exc))


class ExportPage(Page):
    """Exporte le modèle actif (`a2m_model.h` + bibliothèque C) et vérifie la parité."""

    def __init__(self, config: Config, palette: Palette, parent: QWidget | None = None) -> None:
        super().__init__("Export C", "Le modèle actif en fichiers C, prêts pour l'ESP32", parent)
        self._cfg = config
        self._model: LinearModel | None = None
        self._model_error = ""
        self._worker: ParityWorker | None = None
        self._compiler = find_c_compiler()

        self._folder_btn = QPushButton("Ouvrir le dossier")
        self._folder_btn.clicked.connect(self.open_folder)
        self.actions.addWidget(self._folder_btn)
        self._export_btn = QPushButton("Exporter")
        self._export_btn.setObjectName("Primary")
        self._export_btn.clicked.connect(self.export)
        self.actions.addWidget(self._export_btn)

        top = QHBoxLayout()
        top.setSpacing(16)

        # ---- modèle -----------------------------------------------------
        model_card = Card("Modèle exporté")
        self._model_pill = StatusPill()
        model_card.header.addWidget(self._model_pill)
        self._model_text = QLabel()
        self._model_text.setWordWrap(True)
        model_card.body.addWidget(self._model_text)
        self._export_text = QLabel()
        self._export_text.setObjectName("Muted")
        self._export_text.setWordWrap(True)
        model_card.body.addWidget(self._export_text)
        model_card.body.addStretch()
        top.addWidget(model_card, stretch=1)

        # ---- parité -----------------------------------------------------
        parity_card = Card("Parité Python / C")
        self._parity_btn = QPushButton("Vérifier la parité")
        self._parity_btn.clicked.connect(self.check_parity)
        parity_card.header.addWidget(self._parity_btn)
        self._parity_text = QLabel()
        self._parity_text.setObjectName("Muted")
        self._parity_text.setWordWrap(True)
        parity_card.body.addWidget(self._parity_text)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(6)
        self._pills: dict[str, StatusPill] = {}
        self._details: dict[str, QLabel] = {}
        for row, precision in enumerate(PRECISIONS):
            name, hint = PRECISION_LABELS[precision]
            label = QLabel(name)
            label.setToolTip(hint)
            grid.addWidget(label, 2 * row, 0)
            pill = StatusPill()
            grid.addWidget(pill, 2 * row, 1)
            detail = QLabel()
            detail.setObjectName("Mono")
            detail.setWordWrap(True)
            grid.addWidget(detail, 2 * row + 1, 0, 1, 3)
            self._pills[precision] = pill
            self._details[precision] = detail
        grid.setColumnStretch(2, 1)
        parity_card.body.addLayout(grid)
        parity_card.body.addStretch()
        top.addWidget(parity_card, stretch=1)
        self.content.addLayout(top)

        # ---- aperçu -----------------------------------------------------
        preview_card = Card(MODEL_HEADER)
        files = QLabel(f"exporté avec {' et '.join(LIBRARY_FILES)}")
        files.setObjectName("Muted")
        preview_card.header.addWidget(files)
        self._preview = QPlainTextEdit()
        self._preview.setObjectName("Code")
        self._preview.setReadOnly(True)
        self._preview.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        preview_card.body.addWidget(self._preview)
        self.content.addWidget(preview_card, stretch=1)

        self.reload_model()

    # ------------------------------------------------------------------
    # Modèle
    # ------------------------------------------------------------------

    @property
    def model(self) -> LinearModel | None:
        """Modèle actif (None s'il n'y en a pas ou s'il est illisible)."""
        return self._model

    @property
    def export_dir(self) -> Path:
        """Dossier d'export."""
        return Path(self._cfg.export_dir)

    def reload_model(self) -> None:
        """Relit le modèle actif et met à jour l'aperçu (sans effet pendant un test)."""
        if self.is_checking:
            return
        previous = self._model.model_id if self._model else None
        self._model, self._model_error = None, ""
        path = active_model_path(self._cfg.models_dir)
        if path is not None:
            try:
                self._model = LinearModel.load(path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                self._model_error = f"Modèle {path.name} illisible : {exc}"
        preview = ""
        if self._model is not None:
            try:
                preview = render_model_header(self._model)
            except ExportError as exc:
                self._model_error = f"Modèle non exportable : {exc}"
        self._preview.setPlainText(preview)
        self._update_model_card()
        current = self._model.model_id if self._model else None
        if current is None or current != previous or not self._parity_text.text():
            self._reset_parity()  # résultats gardés tant que le modèle ne change pas

    def _update_model_card(self) -> None:
        m = self._model
        exportable = m is not None and not self._model_error
        self._export_btn.setEnabled(exportable)
        if m is None or self._model_error:
            self._model_pill.set_state(
                "Aucun modèle" if m is None and not self._model_error else "Erreur",
                "error" if self._model_error else "warn",
            )
            self._model_text.setText(
                self._model_error
                or "Entraînez puis enregistrez un modèle depuis la page Entraînement."
            )
            self._export_text.setText("")
            return
        self._model_pill.set_state("Prêt", "ok")
        loso = "—" if m.loso_accuracy is None else f"{100 * m.loso_accuracy:.0f} %"
        self._model_text.setText(
            f"{CLASSIFIERS.get(m.classifier, m.classifier)} du {fmt_date(_parse(m.trained_at))} · "
            f"{len(m.sessions)} sessions · LOSO {loso}\n"
            f"{len(m.channel_names)} voies à {m.fs:g} Hz · fenêtre {m.window_ms:g} ms, "
            f"pas {m.step_ms:g} ms · {len(m.feature_names)} features · "
            f"{', '.join(gesture_name(c) for c in m.classes)}"
        )
        target = self.export_dir / MODEL_HEADER
        if target.exists():
            same = target.read_text(encoding="utf-8").count(f'"{m.model_id}"') > 0
            when = datetime.fromtimestamp(target.stat().st_mtime)
            self._export_text.setText(
                f"Dernier export le {fmt_date(when)} dans {self.export_dir}"
                + ("" if same else " (un autre modèle : réexporter)")
            )
        else:
            self._export_text.setText(f"Pas encore exporté. Dossier : {self.export_dir}")

    def export(self) -> list[Path]:
        """Écrit les fichiers C du modèle actif ; renvoie les fichiers écrits."""
        if self._model is None or self._model_error:
            return []
        try:
            written = export_model(self._model, self.export_dir)
        except (ExportError, OSError) as exc:
            self._export_text.setText(f"Export impossible : {exc}")
            return []
        self._preview.setPlainText(written[0].read_text(encoding="utf-8"))
        self._export_text.setText(
            f"{len(written)} fichiers écrits dans {self.export_dir.resolve()} : "
            f"{', '.join(p.name for p in written)}"
        )
        return written

    def open_folder(self) -> None:
        """Ouvre le dossier d'export dans l'explorateur."""
        directory = self.export_dir.resolve()
        directory.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    # ------------------------------------------------------------------
    # Parité
    # ------------------------------------------------------------------

    @property
    def is_checking(self) -> bool:
        """Un test de parité est en cours."""
        return self._worker is not None and self._worker.isRunning()

    def _reset_parity(self) -> None:
        for precision in PRECISIONS:
            self._pills[precision].set_state("Non vérifiée", "neutral")
            self._details[precision].setText("")
        session = parity_session(self._model, self._cfg.sessions_dir) if self._model else None
        if self._compiler is None:
            self._parity_text.setText(
                "Aucun compilateur C trouvé (gcc ou clang). Installez MinGW ou MSYS2, ou "
                "indiquez son chemin dans la variable d'environnement A2M_CC."
            )
        elif self._model is None or self._model_error:
            self._parity_text.setText("Il faut un modèle exportable.")
        elif session is None:
            self._parity_text.setText(
                "Aucune des sessions d'entraînement du modèle n'est présente dans "
                f"{self._cfg.sessions_dir}."
            )
        else:
            self._parity_text.setText(
                f"Le même signal (session {session.stem}) passe dans Python et dans le C "
                f"compilé par {Path(self._compiler).name} : filtre, features, scores, classe."
            )
        self._parity_btn.setEnabled(
            self._compiler is not None and session is not None and not self._model_error
        )

    def check_parity(self) -> bool:
        """Lance le test en arrière-plan ; False s'il ne peut pas démarrer."""
        if self.is_checking or self._model is None or self._compiler is None:
            return False
        session = parity_session(self._model, self._cfg.sessions_dir)
        if session is None:
            return False
        for precision in PRECISIONS:
            self._pills[precision].set_state("Compilation…", "neutral")
            self._details[precision].setText("")
        self._parity_btn.setEnabled(False)
        self._export_btn.setEnabled(False)
        worker = ParityWorker(self._model, session, self._compiler)
        worker.report_ready.connect(self._on_report)
        worker.failed.connect(self._on_failed)
        worker.finished.connect(self._on_finished)
        self._worker = worker
        worker.start()
        return True

    def _on_report(self, report: ParityReport) -> None:
        pill = self._pills[report.precision]
        if report.passed:
            identical = report.chain_matches == report.n_windows
            pill.set_state("Identique" if identical else "Conforme", "ok")
        else:
            pill.set_state("Écart", "error")
        detail = (
            f"{report.chain_matches}/{report.n_windows} fenêtres de même classe · "
            f"features ±{report.feature_error:.0e}"
            + (f", ZC ±{report.zc_error}" if report.zc_error else "")
            + f" · scores ±{report.score_error:.0e}"
        )
        if report.mismatch_margins:
            detail += (
                f"\n{len(report.mismatch_margins)} fenêtre(s) divergente(s), écart entre les "
                f"deux meilleurs gestes ≤ {max(report.mismatch_margins):.2g} : "
                "à la frontière entre deux gestes"
            )
        if report.warnings:
            detail += f"\nAvertissements du compilateur :\n{report.warnings}"
        self._details[report.precision].setText(detail)

    def _on_failed(self, message: str) -> None:
        for precision in PRECISIONS:
            if self._pills[precision].text() == "Compilation…":
                self._pills[precision].set_state("Échec", "error")
        self._details[PRECISIONS[0]].setText(message)

    def _on_finished(self) -> None:
        self._worker = None
        self._parity_btn.setEnabled(True)
        self._export_btn.setEnabled(self._model is not None and not self._model_error)

    def shutdown(self) -> None:
        """Attend la fin d'un test en cours (avant fermeture)."""
        if self._worker is not None:
            self._worker.wait()

    def showEvent(self, event) -> None:  # type: ignore[override]
        """Relit le modèle actif à chaque affichage (un nouvel entraînement a pu le changer)."""
        super().showEvent(event)
        self.reload_model()

    def apply_palette(self, palette: Palette) -> None:
        """Rien à dessiner hors QSS."""
