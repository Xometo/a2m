"""Test autonome du MuscleBIT via l'API Python PLUX (sans interface).

Vérifie que le module `plux` se charge, liste les appareils, acquiert
les voies EMG à 1 kHz, détecte les trous via l'index d'échantillon
(`nSeq`) et sauvegarde un CSV au format de référence + un `.json` voisin.

Le module PLUX (`plux.pyd`, `LibFT4222-64.dll`, `LibFT4222AB-64.dll`)
vient du dossier `Win64_313` du dépôt pluxbiosignals/python-samples.
Il est cherché dans `--plux-dir`, puis `$PLUX_DIR`, puis `vendor/plux/`.

Usage :
    python scripts/test_musclebit.py --list
    python scripts/test_musclebit.py --address BTH00:07:80:XX:XX:XX
    python scripts/test_musclebit.py --address ... --duration 10 --notes "ch1 fléchisseurs"

Code de sortie : 0 si l'acquisition est complète et au bon débit, 1 si des
échantillons manquent ou si le débit dévie, 2 en cas d'erreur.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from a2m.core.config import Config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PLUX_DIR = REPO_ROOT / "vendor" / "plux"
DEFAULT_OUT_DIR = REPO_ROOT / "data" / "sessions"
LABELS = ("repos", "main_ouverte", "main_fermee", "pince", "pointer")
RATE_TOLERANCE = 0.02  # écart relatif toléré entre débit mesuré et fs


# --------------------------------------------------------------------------
# Logique pure (testable sans matériel)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Gap:
    """Discontinuité dans la suite des index d'échantillon."""

    after_seq: int  # dernier nSeq reçu avant la discontinuité
    step: int  # écart observé (1 = normal ; >1 = perte ; <=0 = doublon/retour)

    @property
    def missing(self) -> int:
        """Nombre d'échantillons perdus (0 pour un doublon ou un retour arrière)."""
        return max(self.step - 1, 0)


@dataclass(frozen=True)
class AcquisitionReport:
    """Bilan d'une acquisition."""

    received: int
    expected: int  # couverts par l'index : dernier - premier + 1
    lost: int
    gaps: list[Gap]
    measured_fs: float | None
    fs: float

    @property
    def rate_ok(self) -> bool:
        """Vrai si le débit mesuré est dans la tolérance."""
        if self.measured_fs is None:
            return False
        return abs(self.measured_fs - self.fs) / self.fs <= RATE_TOLERANCE

    @property
    def ok(self) -> bool:
        """Vrai si aucun trou et débit correct."""
        return not self.gaps and self.rate_ok


def find_gaps(seqs: npt.ArrayLike) -> list[Gap]:
    """Trouve les discontinuités dans une suite d'index d'échantillon."""
    s = np.asarray(seqs, dtype=np.int64)
    if s.size < 2:
        return []
    steps = np.diff(s)
    return [Gap(int(s[i]), int(steps[i])) for i in np.flatnonzero(steps != 1)]


def build_report(
    seqs: npt.ArrayLike, fs: float, t_first: float | None, t_last: float | None
) -> AcquisitionReport:
    """Calcule le bilan : reçus, attendus, perdus, trous, débit mesuré."""
    s = np.asarray(seqs, dtype=np.int64)
    gaps = find_gaps(s)
    expected = int(s[-1] - s[0] + 1) if s.size else 0
    measured_fs = None
    if s.size > 1 and t_first is not None and t_last is not None and t_last > t_first:
        measured_fs = (s.size - 1) / (t_last - t_first)
    return AcquisitionReport(
        received=int(s.size),
        expected=expected,
        lost=sum(g.missing for g in gaps),
        gaps=gaps,
        measured_fs=measured_fs,
        fs=fs,
    )


def build_dataframe(
    seqs: npt.ArrayLike,
    frames: npt.ArrayLike,
    fs: float,
    channel_names: list[str],
    label: str,
    session_id: str,
    rep: int,
) -> pd.DataFrame:
    """Construit le tableau au format CSV de référence.

    `timestamp_s` est dérivé de l'index d'échantillon relatif au premier
    reçu : un échantillon perdu laisse un saut visible dans les temps.
    """
    s = np.asarray(seqs, dtype=np.int64)
    data = np.asarray(frames, dtype=np.int64).reshape(s.size, -1)
    if data.shape[1] != len(channel_names):
        raise ValueError(f"{data.shape[1]} voies reçues, {len(channel_names)} noms fournis")
    df = pd.DataFrame({"timestamp_s": (s - s[0]) / fs if s.size else s.astype(float)})
    for i, name in enumerate(channel_names):
        df[name] = data[:, i]
    df["label"] = label
    df["session_id"] = session_id
    df["rep"] = rep
    return df


def ports_to_mask(ports: list[int]) -> int:
    """Convertit une liste de ports (1 = premier) en masque de bits PLUX."""
    if not ports or any(p < 1 for p in ports):
        raise ValueError(f"ports invalides : {ports}")
    mask = 0
    for p in ports:
        mask |= 1 << (p - 1)
    return mask


# --------------------------------------------------------------------------
# Accès au module PLUX
# --------------------------------------------------------------------------


def import_plux(plux_dir: Path | None) -> tuple[ModuleType, list[Any]]:
    """Importe `plux` après avoir ajouté ses dossiers candidats au chemin.

    Renvoie le module et les poignées `add_dll_directory` (à garder en vie).
    """
    dll_handles: list[Any] = []
    env_dir = os.environ.get("PLUX_DIR")
    for candidate in (plux_dir, Path(env_dir) if env_dir else None, DEFAULT_PLUX_DIR):
        if candidate is not None and candidate.is_dir():
            sys.path.insert(0, str(candidate))
            if hasattr(os, "add_dll_directory"):
                dll_handles.append(os.add_dll_directory(str(candidate)))
    try:
        import plux  # type: ignore[import-not-found]
    except ImportError as exc:
        py = f"{sys.version_info.major}.{sys.version_info.minor}"
        print(
            f"Impossible d'importer le module PLUX : {exc}\n"
            f"Python {py} {platform.architecture()[0]}. Copier plux.pyd, LibFT4222-64.dll et "
            f"LibFT4222AB-64.dll (dossier Win64_{py.replace('.', '')} de "
            f"pluxbiosignals/python-samples) dans {DEFAULT_PLUX_DIR} "
            "ou passer --plux-dir.",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc
    return plux, dll_handles


def list_devices(plux: ModuleType, domain: str | None) -> list[tuple[str, str]]:
    """Liste les appareils PLUX visibles : [(adresse, description), ...]."""
    found = plux.BaseDev.findDevices(domain) if domain else plux.BaseDev.findDevices()
    return [(str(d[0]), str(d[1])) for d in found]


def make_recorder_class(plux: ModuleType) -> type:
    """Crée la classe d'acquisition dérivée de `plux.SignalsDev`."""

    class Recorder(plux.SignalsDev):  # type: ignore[misc, name-defined]
        """Empile les trames reçues ; s'arrête quand l'index couvre la durée."""

        def __init__(self, address: str, n_target: int) -> None:
            try:
                plux.SignalsDev.__init__(self, address)
            except Exception:
                # Forme utilisée dans les exemples officiels PLUX.
                plux.MemoryDev.__init__(address)
            self.n_target = n_target
            self.seqs: list[int] = []
            self.frames: list[tuple[int, ...]] = []
            self.t_first: float | None = None
            self.t_last: float | None = None

        def onRawFrame(self, nSeq: int, data: tuple[int, ...]) -> bool:  # noqa: N802, N803
            """Callback PLUX : renvoyer True arrête `loop()`."""
            now = time.perf_counter()
            if self.t_first is None:
                self.t_first = now
            self.t_last = now
            self.seqs.append(nSeq)
            self.frames.append(tuple(data))
            return nSeq - self.seqs[0] + 1 >= self.n_target

    return Recorder


# --------------------------------------------------------------------------
# Programme principal
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None, cfg: Config) -> argparse.Namespace:
    """Analyse la ligne de commande."""
    p = argparse.ArgumentParser(description="Test d'acquisition MuscleBIT (API PLUX).")
    p.add_argument("--list", action="store_true", help="lister les appareils et quitter")
    p.add_argument("--domain", help="restreindre la recherche : BTH, BLE ou USB")
    p.add_argument("--address", help="adresse de l'appareil (sinon : seul appareil trouvé)")
    p.add_argument("--duration", type=float, default=10.0, help="durée en secondes")
    p.add_argument("--fs", type=float, default=cfg.fs, help="fréquence d'échantillonnage")
    p.add_argument(
        "--ports",
        default=",".join(str(i + 1) for i in range(cfg.n_channels)),
        help="ports actifs, ex. 1,2,3,4",
    )
    p.add_argument("--bits", type=int, choices=(8, 16), default=16, help="résolution ADC")
    p.add_argument("--label", choices=LABELS, default="repos")
    p.add_argument("--rep", type=int, default=0)
    p.add_argument("--notes", default="", help="placement des électrodes, remarques")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--plux-dir", type=Path, help="dossier contenant plux.pyd")
    return p.parse_args(argv)


def print_report(report: AcquisitionReport, frames: list[tuple[int, ...]], bits: int) -> None:
    """Affiche le bilan d'acquisition et des statistiques par voie."""
    print("\n=== Bilan ===")
    print(f"Échantillons reçus   : {report.received}")
    print(f"Couverts par l'index : {report.expected}")
    print(f"Perdus               : {report.lost}")
    if report.measured_fs is not None:
        print(f"Débit mesuré         : {report.measured_fs:.1f} Hz (attendu {report.fs:.0f})")
    print(f"Discontinuités       : {len(report.gaps)}")
    for g in report.gaps[:10]:
        kind = f"{g.missing} perdu(s)" if g.step > 1 else f"pas anormal {g.step}"
        print(f"  après nSeq={g.after_seq} : {kind}")
    if len(report.gaps) > 10:
        print(f"  ... et {len(report.gaps) - 10} autres")

    if frames:
        data = np.asarray(frames, dtype=np.int64)
        full_scale = (1 << bits) - 1
        print("\nVoie   moyenne    écart-type   min     max    saturation")
        for i in range(data.shape[1]):
            col = data[:, i]
            sat = np.mean((col <= 0) | (col >= full_scale)) * 100
            print(
                f"ch{i + 1:<4} {col.mean():9.1f} {col.std():11.1f} "
                f"{col.min():6d} {col.max():7d} {sat:8.1f} %"
            )
    print("\nRÉSULTAT :", "OK" if report.ok else "PROBLÈME (voir ci-dessus)")


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée."""
    cfg = Config()
    args = parse_args(argv, cfg)
    plux, _dll_handles = import_plux(args.plux_dir)
    print(f"Module PLUX chargé : {getattr(plux, '__file__', '?')}")

    if args.list or not args.address:
        print("Recherche des appareils (peut prendre ~10 s en Bluetooth)...")
        devices = list_devices(plux, args.domain)
        for addr, desc in devices:
            print(f"  {addr}  {desc}")
        if not devices:
            print("Aucun appareil trouvé (hub allumé ? dongle branché ? appairé ?).")
            return 2
        if args.list:
            return 0
        if len(devices) > 1:
            print("Plusieurs appareils : préciser --address.")
            return 2
        args.address = devices[0][0]

    ports = [int(p) for p in args.ports.split(",")]
    mask = ports_to_mask(ports)
    channel_names = [f"ch{i + 1}" for i in range(len(ports))]
    n_target = int(round(args.duration * args.fs))

    print(f"Connexion à {args.address}...")
    recorder_cls = make_recorder_class(plux)
    try:
        dev = recorder_cls(args.address, n_target)
    except Exception as exc:
        print(f"Connexion impossible : {exc}")
        return 2

    properties: dict[str, Any] = {}
    try:
        properties = {str(k): str(v) for k, v in dict(dev.getProperties()).items()}
        print(f"Propriétés : {properties}")
    except Exception as exc:
        print(f"(propriétés indisponibles : {exc})")

    started_at = datetime.now()
    print(f"Acquisition {args.duration:g} s, {args.fs:g} Hz, ports {ports}, {args.bits} bits...")
    try:
        dev.start(args.fs, mask, args.bits)
        dev.loop()  # bloque jusqu'à ce que onRawFrame renvoie True
    except Exception as exc:
        print(f"Erreur pendant l'acquisition : {exc}")
    finally:
        for action in (dev.stop, dev.close):
            try:
                action()
            except Exception:
                pass

    if not dev.seqs:
        print("Aucune trame reçue.")
        return 2

    report = build_report(dev.seqs, args.fs, dev.t_first, dev.t_last)
    print_report(report, dev.frames, args.bits)

    session_id = f"musclebit_test_{started_at:%Y%m%d_%H%M%S}"
    df = build_dataframe(
        dev.seqs, dev.frames, args.fs, channel_names, args.label, session_id, args.rep
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / f"{session_id}.csv"
    df.to_csv(csv_path, index=False, float_format="%.6f")
    meta = {
        "session_id": session_id,
        "date": started_at.isoformat(timespec="seconds"),
        "fs": args.fs,
        "source": "muscle_bit",
        "device_address": args.address,
        "device_properties": properties,
        "ports": ports,
        "channel_names": channel_names,
        "adc_bits": args.bits,
        "units": "adc_raw",
        "duration_requested_s": args.duration,
        "first_seq": int(dev.seqs[0]),
        "report": {
            **{k: v for k, v in asdict(report).items() if k != "gaps"},
            "gaps": [{"after_seq": g.after_seq, "step": g.step} for g in report.gaps],
        },
        "notes": args.notes,
    }
    csv_path.with_suffix(".json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nCSV : {csv_path}\nJSON : {csv_path.with_suffix('.json')}")
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
