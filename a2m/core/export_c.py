"""Export du modèle en C (ESP32) et test de parité Python / C (sans Qt).

Fichiers exportés (dossier prêt à copier dans le projet ESP32) :

- `a2m_model.h` : généré, toutes les constantes du modèle (filtre, fenêtrage,
  normalisation, coefficients, classes) ;
- `a2m_emg.h`, `a2m_emg.c` : la chaîne de calcul, fixe (`a2m/core/c/`).

Le test de parité compile ces fichiers avec un compilateur C du PC et un petit
programme (`a2m_parity.c`), puis compare ses sorties à celles de Python :

- **classifieur seul** : mêmes features en entrée → mêmes scores et mêmes classes ;
- **chaîne complète** : même signal brut → mêmes fenêtres, features, scores, classes.

En double précision (`-DA2M_USE_DOUBLE`), tout doit être identique aux
arrondis près. En float (ce que calcule l'ESP32), de rares fenêtres à la
frontière entre deux gestes peuvent changer de classe : le rapport les compte.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import numpy.typing as npt
from scipy.signal import sosfilt_zi

from a2m.core.dsp import StreamingFilter, design_sos
from a2m.core.features import FEATURES, FeatureExtractor, feature_names
from a2m.core.ml import CLASSIFIERS, LinearModel
from a2m.core.prediction import model_filter_config

C_DIR = Path(__file__).parent / "c"
MODEL_HEADER = "a2m_model.h"
LIBRARY_FILES = ("a2m_emg.h", "a2m_emg.c")
PARITY_SOURCE = "a2m_parity.c"
PRECISIONS = ("float", "double")

# Compilateurs essayés dans l'ordre, après la variable d'environnement A2M_CC.
COMPILER_NAMES = ("gcc", "clang", "cc")
COMPILER_PATHS = (
    Path("C:/MinGW/bin/gcc.exe"),
    Path("C:/msys64/ucrt64/bin/gcc.exe"),
    Path("C:/msys64/mingw64/bin/gcc.exe"),
    Path("C:/msys64/clang64/bin/clang.exe"),
)

# Tolérances de la double précision (écarts d'ordre d'addition seulement).
DOUBLE_FEATURE_RTOL = 1e-9
DOUBLE_SCORE_ATOL = 1e-7
# En float, part minimale de fenêtres de même classe que Python.
FLOAT_MIN_AGREEMENT = 0.99


class ExportError(Exception):
    """Export ou test de parité impossible (modèle incohérent, compilation, exécution)."""


# --------------------------------------------------------------------------
# Génération de a2m_model.h
# --------------------------------------------------------------------------


def _c_float(value: float) -> str:
    """Littéral C exact (aller-retour garanti en double)."""
    if not np.isfinite(value):
        raise ExportError(f"Valeur non finie dans le modèle : {value}")
    text = repr(float(value))
    return text if any(ch in text for ch in ".en") else text + ".0"


def _c_string(text: str) -> str:
    escaped = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _rows(values: npt.ArrayLike, indent: str = "    ") -> str:
    arr = np.atleast_2d(np.asarray(values, dtype=np.float64))
    return ",\n".join(f"{indent}{{{', '.join(_c_float(v) for v in row)}}}" for row in arr)


def _flat(values: Sequence[float]) -> str:
    return ", ".join(_c_float(v) for v in values)


def check_model(model: LinearModel) -> None:
    """Vérifie que le modèle est exportable tel quel ; lève ExportError sinon."""
    expected = feature_names(model.channel_names)
    if list(model.feature_names) != expected:
        raise ExportError(
            "Ordre des features inattendu : le code C calcule "
            f"{', '.join(FEATURES)} voie par voie ({expected[:4]}…)."
        )
    k, f = len(model.classes), len(model.feature_names)
    if np.shape(model.coef) != (k, f) or len(model.intercept) != k:
        raise ExportError(f"Coefficients de forme {np.shape(model.coef)}, attendu ({k}, {f}).")
    if len(model.mean) != f or len(model.scale) != f:
        raise ExportError("Moyenne ou écart-type de normalisation de mauvaise taille.")
    if any(s == 0 for s in model.scale):
        raise ExportError("Écart-type de normalisation nul.")
    if model.window_samples < 2 or model.step_samples < 1:
        raise ExportError("Fenêtrage invalide.")


def render_model_header(model: LinearModel, generated_at: datetime | None = None) -> str:
    """Contenu de `a2m_model.h` pour ce modèle."""
    check_model(model)
    sos = design_sos(model_filter_config(model))
    zi = sosfilt_zi(sos)
    f = model.filter
    when = (generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M")
    loso = (
        f"{100 * model.loso_accuracy:.1f} %" if model.loso_accuracy is not None else "non mesurée"
    )
    kind = CLASSIFIERS.get(model.classifier, model.classifier)
    n_ch, n_feat, n_cls = len(model.channel_names), len(model.feature_names), len(model.classes)
    classes = ", ".join(_c_string(c) for c in model.classes)
    features = ",\n    ".join(_c_string(n) for n in model.feature_names)

    return f"""\
/*
 * A2M - constantes du modèle {model.model_id}, généré le {when}. Ne pas modifier :
 * réexporter depuis la page « Export C » après un nouvel entraînement.
 *
 * Classifieur : {kind}, entraîné le {model.trained_at[:16].replace("T", " ")}
 * Sessions    : {len(model.sessions)} ({model.n_windows} fenêtres), précision LOSO {loso}
 * Encodage    : UTF-8 (noms de gestes accentués)
 *
 * Un seul fichier .c doit définir A2M_MODEL_IMPLEMENTATION avant de l'inclure
 * (a2m_emg.c le fait) ; les autres n'y voient que des déclarations.
 */
#ifndef A2M_MODEL_H
#define A2M_MODEL_H

#define A2M_MODEL_ID {_c_string(model.model_id)}

/* Acquisition et fenêtrage */
#define A2M_FS {_c_float(model.fs)} /* Hz */
#define A2M_N_CHANNELS {n_ch}
#define A2M_WINDOW {model.window_samples} /* échantillons ({model.window_ms:g} ms) */
#define A2M_STEP {model.step_samples} /* échantillons ({model.step_ms:g} ms) */
#define A2M_ZC_THRESHOLD {_c_float(model.zc_threshold)} /* unité du signal (mV) */

/* Filtre : passe-bande {f["bandpass_low"]:g}-{f["bandpass_high"]:g} Hz \
(Butterworth ordre {int(f["bandpass_order"])}), notch {f["notch_freq"]:g} Hz (Q {f["notch_q"]:g}) */
#define A2M_N_SECTIONS {len(sos)}

/* Features : {", ".join(FEATURES)} pour chaque voie, voie par voie */
#define A2M_N_FEATURES {n_feat}
#define A2M_N_CLASSES {n_cls}

extern const a2m_real A2M_SOS[A2M_N_SECTIONS][6];
extern const a2m_real A2M_ZI[A2M_N_SECTIONS][2];
extern const a2m_real A2M_MEAN[A2M_N_FEATURES];
extern const a2m_real A2M_SCALE[A2M_N_FEATURES];
extern const a2m_real A2M_COEF[A2M_N_CLASSES][A2M_N_FEATURES];
extern const a2m_real A2M_INTERCEPT[A2M_N_CLASSES];
extern const char *const A2M_CLASS_NAMES[A2M_N_CLASSES];
extern const char *const A2M_FEATURE_NAMES[A2M_N_FEATURES];

#ifdef A2M_MODEL_IMPLEMENTATION

/* Biquads b0 b1 b2 a0 a1 a2 (a0 = 1), forme directe II transposée */
const a2m_real A2M_SOS[A2M_N_SECTIONS][6] = {{
{_rows(sos)}
}};

/* État initial pour une entrée constante de 1 (scipy.signal.sosfilt_zi) */
const a2m_real A2M_ZI[A2M_N_SECTIONS][2] = {{
{_rows(zi)}
}};

/* Normalisation : z = (x - A2M_MEAN) / A2M_SCALE */
const a2m_real A2M_MEAN[A2M_N_FEATURES] = {{{_flat(model.mean)}}};
const a2m_real A2M_SCALE[A2M_N_FEATURES] = {{{_flat(model.scale)}}};

/* Scores : score[k] = A2M_INTERCEPT[k] + somme_j A2M_COEF[k][j] * z[j] ; classe = argmax */
const a2m_real A2M_COEF[A2M_N_CLASSES][A2M_N_FEATURES] = {{
{_rows(model.coef)}
}};
const a2m_real A2M_INTERCEPT[A2M_N_CLASSES] = {{{_flat(model.intercept)}}};

const char *const A2M_CLASS_NAMES[A2M_N_CLASSES] = {{{classes}}};
const char *const A2M_FEATURE_NAMES[A2M_N_FEATURES] = {{
    {features}
}};

#endif /* A2M_MODEL_IMPLEMENTATION */
#endif /* A2M_MODEL_H */
"""


def export_model(model: LinearModel, directory: Path) -> list[Path]:
    """Écrit `a2m_model.h` et la bibliothèque C dans `directory` ; renvoie les fichiers."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    header = directory / MODEL_HEADER
    header.write_text(render_model_header(model), encoding="utf-8", newline="\n")
    written = [header]
    for name in LIBRARY_FILES:
        target = directory / name
        shutil.copyfile(C_DIR / name, target)
        written.append(target)
    return written


# --------------------------------------------------------------------------
# Référence Python
# --------------------------------------------------------------------------


@dataclass
class ChainOutput:
    """Sorties de la chaîne complète, une ligne par fenêtre."""

    ends: npt.NDArray[np.int64]  # dernier échantillon de chaque fenêtre
    features: npt.NDArray[np.float64]  # (n, F)
    scores: npt.NDArray[np.float64]  # (n, K)
    classes: npt.NDArray[np.int64]  # index dans model.classes


def reference_chain(model: LinearModel, raw: npt.ArrayLike) -> ChainOutput:
    """Chaîne Python (celle de la prédiction en direct) sur un signal brut (n, voies)."""
    x = np.asarray(raw, dtype=np.float64)
    filtered = StreamingFilter(model_filter_config(model)).process(x)
    extractor = FeatureExtractor(
        model.window_samples, model.step_samples, len(model.channel_names), model.zc_threshold
    )
    features, ends = extractor.push(filtered)
    scores = model.decision_function(features) if len(features) else np.empty((0, 0))
    classes = np.argmax(scores, axis=1) if len(features) else np.empty(0, dtype=np.int64)
    return ChainOutput(ends, features, scores, classes)


# --------------------------------------------------------------------------
# Compilation et exécution du programme de parité
# --------------------------------------------------------------------------


def find_c_compiler() -> str | None:
    """Compilateur C du PC (gcc ou clang) : A2M_CC, puis le PATH, puis les dossiers usuels."""
    env = os.environ.get("A2M_CC")
    if env:
        return env
    for name in COMPILER_NAMES:
        found = shutil.which(name)
        if found:
            return found
    for path in COMPILER_PATHS:
        if path.exists():
            return str(path)
    return None


def _run_env(compiler: str) -> dict[str, str]:
    """PATH complété du dossier du compilateur (DLL d'exécution de MinGW)."""
    env = dict(os.environ)
    folder = str(Path(compiler).parent)
    env["PATH"] = folder + os.pathsep + env.get("PATH", "")
    return env


def build_parity_program(
    model: LinearModel, workdir: Path, compiler: str, precision: str = "float"
) -> tuple[Path, str]:
    """Exporte le modèle dans `workdir` et compile le programme de parité.

    Renvoie (exécutable, avertissements du compilateur). Lève ExportError si
    la compilation échoue.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"Précision inconnue : {precision}")
    workdir = Path(workdir)
    export_model(model, workdir)
    shutil.copyfile(C_DIR / PARITY_SOURCE, workdir / PARITY_SOURCE)
    exe = workdir / f"a2m_parity_{precision}.exe"
    cmd = [compiler, "-std=c99", "-O2", "-Wall", "-Wextra", "-pedantic"]
    if precision == "double":
        cmd.append("-DA2M_USE_DOUBLE")
    cmd += ["-I", str(workdir), str(workdir / "a2m_emg.c"), str(workdir / PARITY_SOURCE)]
    cmd += ["-o", str(exe), "-lm"]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            env=_run_env(compiler),
            timeout=120,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExportError(f"Compilateur {compiler} inutilisable : {exc}") from exc
    if proc.returncode != 0:
        raise ExportError(f"La compilation a échoué :\n{proc.stderr.strip()}")
    return exe, proc.stderr.strip()


def _run(exe: Path, mode: str, payload: bytes, compiler: str) -> bytes:
    folder = exe.parent
    src, dst = folder / f"{mode}_in.bin", folder / f"{mode}_out.bin"
    src.write_bytes(payload)
    try:
        proc = subprocess.run(
            [str(exe), mode, str(src), str(dst)],
            capture_output=True,
            text=True,
            errors="replace",
            env=_run_env(compiler),
            timeout=300,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ExportError(f"Exécution du programme C impossible : {exc}") from exc
    if proc.returncode != 0:
        raise ExportError(f"Le programme C a échoué : {proc.stderr.strip()}")
    return dst.read_bytes()


def _matrix_payload(values: npt.NDArray[np.float64]) -> bytes:
    return struct.pack("<i", len(values)) + np.ascontiguousarray(values, "<f8").tobytes()


def run_c_chain(exe: Path, model: LinearModel, raw: npt.ArrayLike, compiler: str) -> ChainOutput:
    """Chaîne complète en C sur un signal brut (n, voies)."""
    x = np.asarray(raw, dtype=np.float64)
    n_feat, n_cls = len(model.feature_names), len(model.classes)
    record = np.dtype(
        [("end", "<i4"), ("features", "<f8", (n_feat,)), ("scores", "<f8", (n_cls,)), ("k", "<i4")]
    )
    out = np.frombuffer(_run(exe, "chain", _matrix_payload(x), compiler), dtype=record)
    return ChainOutput(
        out["end"].astype(np.int64),
        out["features"].reshape(-1, n_feat),
        out["scores"].reshape(-1, n_cls),
        out["k"].astype(np.int64),
    )


def run_c_classify(
    exe: Path, model: LinearModel, features: npt.ArrayLike, compiler: str
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    """Scores (n, K) et classes (n,) calculés en C pour des features données."""
    f = np.asarray(features, dtype=np.float64)
    n_cls = len(model.classes)
    record = np.dtype([("scores", "<f8", (n_cls,)), ("k", "<i4")])
    out = np.frombuffer(_run(exe, "classify", _matrix_payload(f), compiler), dtype=record)
    return out["scores"].reshape(-1, n_cls), out["k"].astype(np.int64)


# --------------------------------------------------------------------------
# Rapport de parité
# --------------------------------------------------------------------------


def _margins(scores: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Écart entre le meilleur score et le second (petit = fenêtre ambiguë)."""
    if scores.shape[1] < 2:
        return np.full(len(scores), np.inf)
    top = np.sort(scores, axis=1)
    return top[:, -1] - top[:, -2]


ZC_INDEX = FEATURES.index("zc")


def _feature_errors(c: npt.NDArray[np.float64], p: npt.NDArray[np.float64]) -> tuple[float, int]:
    """(plus grand écart relatif de RMS, MAV, WL ; plus grand écart de ZC en nombre de passages).

    L'écart relatif est rapporté à l'amplitude maximale de chaque feature.
    ZC est un comptage : en float, un passage tout juste au seuil peut être
    compté d'un côté et pas de l'autre.
    """
    if c.size == 0:
        return 0.0, 0
    is_zc = np.arange(c.shape[1]) % len(FEATURES) == ZC_INDEX
    cont_c, cont_p = c[:, ~is_zc], p[:, ~is_zc]
    ref = np.maximum(np.max(np.abs(cont_p), axis=0), 1e-12)
    rel = float(np.max(np.abs(cont_c - cont_p) / ref))
    zc = int(np.max(np.abs(c[:, is_zc] - p[:, is_zc])).round())
    return rel, zc


@dataclass
class ParityReport:
    """Comparaison des sorties Python et C sur les mêmes entrées."""

    precision: str  # "float" (ESP32) ou "double"
    compiler: str
    warnings: str  # avertissements du compilateur (vide si aucun)
    # Classifieur seul (mêmes features en entrée)
    n_vectors: int
    classify_matches: int
    classify_score_error: float  # écart absolu maximal des scores
    # Chaîne complète (même signal brut en entrée)
    n_samples: int
    n_windows: int
    windows_aligned: bool  # mêmes fenêtres, aux mêmes échantillons
    chain_matches: int
    feature_error: float  # écart relatif maximal de RMS, MAV, WL
    zc_error: int  # écart maximal de ZC, en nombre de passages par zéro
    score_error: float  # écart absolu maximal des scores
    mismatch_margins: list[float]  # écart des deux meilleurs scores Python, fenêtres divergentes

    @property
    def classify_agreement(self) -> float:
        """Part des vecteurs classés pareil par Python et par C."""
        return self.classify_matches / self.n_vectors if self.n_vectors else 1.0

    @property
    def chain_agreement(self) -> float:
        """Part des fenêtres de même classe dans la chaîne complète."""
        return self.chain_matches / self.n_windows if self.n_windows else 1.0

    @property
    def passed(self) -> bool:
        """Critère de réussite, selon la précision."""
        if not self.windows_aligned:
            return False
        if self.precision == "double":
            return (
                self.classify_matches == self.n_vectors
                and self.chain_matches == self.n_windows
                and self.feature_error <= DOUBLE_FEATURE_RTOL
                and self.zc_error == 0
                and self.score_error <= DOUBLE_SCORE_ATOL
                and self.classify_score_error <= DOUBLE_SCORE_ATOL
            )
        return (
            self.classify_agreement >= FLOAT_MIN_AGREEMENT
            and self.chain_agreement >= FLOAT_MIN_AGREEMENT
        )

    def summary(self) -> str:
        """Résumé d'une ligne, en français."""
        verdict = "identique" if self.passed else "ÉCART"
        return (
            f"{self.precision} : {verdict} · classifieur {self.classify_matches}/{self.n_vectors}"
            f" · chaîne {self.chain_matches}/{self.n_windows} fenêtres"
            f" · features ±{self.feature_error:.1e} (ZC ±{self.zc_error})"
            f" · scores ±{self.score_error:.1e}"
        )


def check_parity(
    model: LinearModel,
    raw: npt.ArrayLike,
    precision: str = "float",
    compiler: str | None = None,
    workdir: Path | None = None,
) -> ParityReport:
    """Compile le C, le fait tourner sur `raw` (n, voies) et compare à Python.

    Lève ExportError si aucun compilateur n'est trouvé ou si la compilation
    ou l'exécution échoue.
    """
    compiler = compiler or find_c_compiler()
    if compiler is None:
        raise ExportError(
            "Aucun compilateur C trouvé (gcc ou clang). Installer MinGW ou MSYS2, "
            "ou indiquer son chemin dans la variable d'environnement A2M_CC."
        )
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(model.channel_names):
        raise ExportError(f"Signal de forme {x.shape}, attendu (n, {len(model.channel_names)}).")

    with tempfile.TemporaryDirectory(prefix="a2m_parity_") as tmp:
        folder = Path(workdir) if workdir is not None else Path(tmp)
        exe, warnings = build_parity_program(model, folder, compiler, precision)
        py = reference_chain(model, x)
        c = run_c_chain(exe, model, x, compiler)
        c_scores, c_classes = run_c_classify(exe, model, py.features, compiler)

    py_classes = py.classes
    aligned = len(c.ends) == len(py.ends) and bool(np.array_equal(c.ends, py.ends))
    if aligned and len(py.ends):
        same = c.classes == py_classes
        feature_error, zc_error = _feature_errors(c.features, py.features)
        score_error = float(np.max(np.abs(c.scores - py.scores)))
        margins = _margins(py.scores)[~same].tolist()
    else:
        same = np.zeros(0, dtype=bool)
        feature_error = score_error = 0.0 if aligned else float("inf")
        zc_error = 0
        margins = []
    return ParityReport(
        precision=precision,
        compiler=compiler,
        warnings=warnings,
        n_vectors=len(py.features),
        classify_matches=int(np.sum(c_classes == py_classes)),
        classify_score_error=(
            float(np.max(np.abs(c_scores - py.scores))) if len(py.features) else 0.0
        ),
        n_samples=len(x),
        n_windows=len(py.ends),
        windows_aligned=aligned,
        chain_matches=int(np.sum(same)),
        feature_error=feature_error,
        zc_error=zc_error,
        score_error=score_error,
        mismatch_margins=margins,
    )
