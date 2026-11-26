"""Source MuscleBIT : acquisition Bluetooth via l'API Python PLUX.

Le module `plux` est un binaire fourni par PLUX (`plux.pyd` + DLL FT4222,
dossier `Win64_313` du dépôt pluxbiosignals/python-samples). Il n'est importé
qu'au `start()` : le reste de l'application, et les tests, n'en dépendent pas.

L'API est à rappels : `loop()` bloque et appelle `onRawFrame(nSeq, data)` à
chaque trame, jusqu'à ce qu'un rappel renvoie True. `read(n)` relance donc la
boucle jusqu'à disposer de n échantillons. Tout (connexion, boucle, arrêt) se
fait dans le thread qui appelle `start()`/`read()`, celui de l'acquisition.

Les trous de transmission sont repérés par l'index d'échantillon `nSeq` :
ils sont comblés en répétant la dernière trame, pour que l'horloge de
l'application (index d'échantillon) reste juste, et comptés dans
`lost_samples`.

Les valeurs sont converties en mV par la fonction de transfert du capteur EMG.
Testé sur un MuscleBIT (carte BITalino, firmware 1282) : 10 bits, 1 kHz sur
4 voies sans perte.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import numpy.typing as npt

from a2m.core.sources.base import DataSource

REQUESTED_BITS = 16  # résolution demandée ; une carte BITalino répond en 10 bits


class MuscleBitError(RuntimeError):
    """Erreur de l'appareil PLUX, avec un message destiné à l'utilisateur."""


# --------------------------------------------------------------------------
# Conversion en mV
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EmgTransfer:
    """Fonction de transfert EMG d'une fiche technique PLUX.

    EMG (mV) = (ADC / 2^bits − 1/2) × VCC / gain × 1000
    """

    name: str
    adc_bits: int
    vcc: float  # V
    gain: float

    @property
    def adc_max(self) -> int:
        """Valeur maximale du convertisseur."""
        return (1 << self.adc_bits) - 1

    def to_mv(self, raw: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Convertit des valeurs brutes du convertisseur en mV."""
        values = np.asarray(raw, dtype=np.float64)
        return (values / (1 << self.adc_bits) - 0.5) * self.vcc / self.gain * 1000.0


# Fiches techniques « EMG Sensor » de BITalino (r)evolution et de biosignalsplux.
BITALINO_EMG = EmgTransfer("BITalino", adc_bits=10, vcc=3.3, gain=1009.0)
BIOSIGNALSPLUX_EMG = EmgTransfer("biosignalsplux", adc_bits=16, vcc=3.0, gain=1000.0)


def transfer_for(properties: dict[str, Any]) -> EmgTransfer:
    """Choisit la fonction de transfert d'après les propriétés de l'appareil."""
    description = str(properties.get("description", "")).lower()
    return BITALINO_EMG if "bitalino" in description else BIOSIGNALSPLUX_EMG


# --------------------------------------------------------------------------
# Réassemblage des trames
# --------------------------------------------------------------------------


class FrameAssembler:
    """Range les trames dans l'ordre de `nSeq` et comble les trous.

    Un trou de k échantillons est rempli par k copies de la dernière trame
    reçue ; une trame dont l'index n'avance pas (doublon, retour) est ignorée.
    """

    def __init__(self, n_channels: int) -> None:
        self._n_channels = n_channels
        self._rows: list[tuple[int, ...]] = []
        self._last_seq: int | None = None
        self._last_row: tuple[int, ...] | None = None
        self.received = 0
        self.lost = 0
        self.dropped = 0

    @property
    def available(self) -> int:
        """Échantillons prêts à être lus."""
        return len(self._rows)

    def push(self, seq: int, frame: Sequence[int]) -> None:
        """Ajoute une trame reçue."""
        row = tuple(int(v) for v in frame[: self._n_channels])
        if len(row) != self._n_channels:
            raise MuscleBitError(
                f"Trame de {len(row)} voie(s) reçue, {self._n_channels} attendue(s)."
            )
        if self._last_seq is not None:
            step = seq - self._last_seq
            if step <= 0:
                self.dropped += 1
                return
            if step > 1:
                fill = self._last_row if self._last_row is not None else row
                self._rows.extend([fill] * (step - 1))
            self.lost += step - 1
        self._last_seq = seq
        self._last_row = row
        self.received += 1
        self._rows.append(row)

    def take(self, n: int) -> npt.NDArray[np.int64]:
        """Retire et renvoie les n premiers échantillons, forme (n, n_channels)."""
        if n > len(self._rows):
            raise ValueError(f"{n} échantillons demandés, {len(self._rows)} disponibles.")
        out = np.asarray(self._rows[:n], dtype=np.int64).reshape(n, self._n_channels)
        del self._rows[:n]
        return out


# --------------------------------------------------------------------------
# Chargement du module PLUX
# --------------------------------------------------------------------------


def load_plux(plux_dir: Path | None) -> tuple[ModuleType, list[Any]]:
    """Importe `plux` depuis `plux_dir` (puis `$PLUX_DIR`).

    Renvoie le module et les poignées `add_dll_directory`, à garder en vie
    tant que le module sert.
    """
    handles: list[Any] = []
    env_dir = os.environ.get("PLUX_DIR")
    for candidate in (plux_dir, Path(env_dir) if env_dir else None):
        if candidate is not None and candidate.is_dir():
            path = str(candidate.resolve())
            if path not in sys.path:
                sys.path.insert(0, path)
            if hasattr(os, "add_dll_directory"):
                handles.append(os.add_dll_directory(path))
    try:
        import plux  # type: ignore[import-not-found]
    except ImportError as exc:
        py = f"{sys.version_info.major}{sys.version_info.minor}"
        raise MuscleBitError(
            f"Module PLUX introuvable ({exc}). Copier plux.pyd, LibFT4222-64.dll et "
            f"LibFT4222AB-64.dll (dossier Win64_{py} de pluxbiosignals/python-samples) "
            f"dans {plux_dir}."
        ) from exc
    return plux, handles


def find_devices(plux: ModuleType) -> list[tuple[str, str]]:
    """Liste les appareils PLUX visibles : [(adresse, description), ...]."""
    return [(str(d[0]), str(d[1])) for d in plux.BaseDev.findDevices()]


def search_devices(plux_dir: Path | None) -> list[tuple[str, str]]:
    """Recherche Bluetooth des appareils PLUX (~10 s, bloquant) : [(adresse, description), ...].

    Lève MuscleBitError si le module PLUX est introuvable. Le hub doit être
    allumé et libre (OpenSignals fermé, pas d'acquisition en cours).
    """
    plux, handles = load_plux(plux_dir)
    try:
        return find_devices(plux)
    except Exception as exc:  # erreur du pilote, message tel quel
        raise MuscleBitError(f"Recherche Bluetooth impossible : {exc}") from exc
    finally:
        del handles  # le module est chargé : les dossiers de DLL ne servent plus


def ports_to_mask(ports: Sequence[int]) -> int:
    """Masque de voies PLUX : port 1 → bit 0, etc."""
    mask = 0
    for port in ports:
        if not 1 <= port <= 16:
            raise ValueError(f"Port invalide : {port} (1 à 16)")
        mask |= 1 << (port - 1)
    return mask


# --------------------------------------------------------------------------
# Source
# --------------------------------------------------------------------------


class MuscleBitSource(DataSource):
    """Source EMG temps réel : MuscleBIT (BITalino) ou autre appareil PLUX.

    `start()` se connecte (et cherche l'appareil si l'adresse est vide), ce
    qui peut prendre plusieurs secondes : l'appeler depuis le thread
    d'acquisition. `read()` bloque au rythme de l'appareil et lève
    `MuscleBitError` si plus rien n'arrive pendant `timeout_s`.
    """

    def __init__(
        self,
        address: str = "",
        fs: float = 1000.0,
        ports: Sequence[int] = (1, 2, 3, 4),
        plux_dir: Path | None = Path("vendor/plux"),
        timeout_s: float = 2.0,
        plux_module: ModuleType | None = None,
    ) -> None:
        """
        Parameters
        ----------
        address:
            Adresse de l'appareil (ex. « BTH98:D3:11:FE:39:8F ») ; vide = le seul
            appareil trouvé par la recherche.
        fs:
            Fréquence d'échantillonnage demandée en Hz.
        ports:
            Ports analogiques lus, dans l'ordre des voies (1 = A1).
        plux_dir:
            Dossier contenant `plux.pyd`.
        timeout_s:
            Délai sans donnée au-delà duquel la connexion est jugée perdue.
        plux_module:
            Module PLUX déjà importé (tests : module factice).
        """
        if not ports:
            raise ValueError("Au moins un port est nécessaire.")
        self._address = address
        self._fs = fs
        self._ports = list(ports)
        self._mask = ports_to_mask(self._ports)
        self._plux_dir = plux_dir
        self._timeout_s = timeout_s
        self._plux = plux_module
        self._dll_handles: list[Any] = []

        self._device: Any = None
        self._assembler = FrameAssembler(len(self._ports))
        self._transfer = BITALINO_EMG
        self._properties: dict[str, str] = {}
        self._target = 0
        self._timed_out = False
        self._is_running = False

    # ------------------------------------------------------------------
    # Propriétés DataSource
    # ------------------------------------------------------------------

    @property
    def fs(self) -> float:
        return self._fs

    @property
    def n_channels(self) -> int:
        return len(self._ports)

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def lost_samples(self) -> int:
        return self._assembler.lost

    # ------------------------------------------------------------------
    # Informations sur l'appareil (après start)
    # ------------------------------------------------------------------

    @property
    def address(self) -> str:
        """Adresse utilisée (trouvée par la recherche si elle était vide)."""
        return self._address

    @property
    def properties(self) -> dict[str, str]:
        """Propriétés renvoyées par l'appareil (description, firmware…)."""
        return dict(self._properties)

    @property
    def transfer(self) -> EmgTransfer:
        """Fonction de transfert utilisée pour la conversion en mV."""
        return self._transfer

    # ------------------------------------------------------------------
    # Cycle de vie
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Se connecte à l'appareil et lance l'acquisition."""
        if self._is_running:
            return
        if self._plux is None:
            self._plux, self._dll_handles = load_plux(self._plux_dir)
        plux = self._plux

        if not self._address:
            self._address = self._discover(plux)

        device_cls = _make_device_class(plux)
        try:
            device = device_cls(self._address)
        except Exception as exc:
            raise MuscleBitError(
                f"Connexion impossible à {self._address} : {str(exc).rstrip('.')}. "
                "Hub allumé ? OpenSignals entièrement fermé (il garde la connexion Bluetooth) ?"
            ) from exc
        device.owner = self
        self._device = device
        try:
            self._properties = {str(k): str(v) for k, v in dict(device.getProperties()).items()}
        except Exception:
            self._properties = {}
        self._transfer = transfer_for(self._properties)
        self._assembler = FrameAssembler(len(self._ports))
        self._timed_out = False
        try:
            device.setTimeout(int(self._timeout_s * 1000))
            device.start(self._fs, self._mask, REQUESTED_BITS)
        except Exception as exc:
            self._close_device()
            raise MuscleBitError(f"Démarrage de l'acquisition refusé : {exc}") from exc
        self._is_running = True

    def stop(self) -> None:
        """Arrête l'acquisition et ferme la connexion."""
        self._is_running = False
        if self._device is not None:
            try:
                self._device.stop()
            except Exception:
                pass  # appareil déjà déconnecté
            self._close_device()

    # ------------------------------------------------------------------
    # Lecture
    # ------------------------------------------------------------------

    def read(self, n: int) -> npt.NDArray[np.float64]:
        """Renvoie n échantillons en mV, forme (n, n_channels)."""
        if not self._is_running or self._device is None:
            raise RuntimeError("MuscleBitSource non démarrée ; appelez start() d'abord.")
        self._target = n
        while self._assembler.available < n:
            self._device.loop()  # rend la main quand _on_frame ou _on_timeout renvoie True
            if self._timed_out:
                raise MuscleBitError(
                    f"Plus de données depuis {self._timeout_s:g} s : hub éteint, batterie "
                    "vide ou hors de portée."
                )
        return self._transfer.to_mv(self._assembler.take(n))

    # ------------------------------------------------------------------
    # Rappels de l'appareil (appelés dans loop())
    # ------------------------------------------------------------------

    def _on_frame(self, seq: int, data: Sequence[int]) -> bool:
        self._assembler.push(seq, data)
        return self._assembler.available >= self._target

    def _on_timeout(self) -> bool:
        self._timed_out = True
        return True

    # ------------------------------------------------------------------
    # Interne
    # ------------------------------------------------------------------

    def _discover(self, plux: ModuleType) -> str:
        devices = find_devices(plux)
        if not devices:
            raise MuscleBitError(
                "Aucun appareil PLUX trouvé : hub allumé, dongle Bluetooth branché, "
                "OpenSignals fermé ?"
            )
        if len(devices) > 1:
            listing = ", ".join(f"{a} ({d})" for a, d in devices)
            raise MuscleBitError(
                f"Plusieurs appareils trouvés : {listing}. Préciser muscle_bit_address."
            )
        return devices[0][0]

    def _close_device(self) -> None:
        device, self._device = self._device, None
        if device is not None:
            try:
                device.close()
            except Exception:
                pass


def _make_device_class(plux: ModuleType) -> type:
    """Classe d'appareil dérivée de `plux.SignalsDev`, qui renvoie ses rappels à la source."""

    class _Device(plux.SignalsDev):  # type: ignore[misc, name-defined]
        # Le constructeur du module binaire n'accepte que l'adresse : la source
        # est rattachée après coup (attribut `owner`).
        owner: MuscleBitSource

        def onRawFrame(self, nSeq: int, data: Sequence[int]) -> bool:  # noqa: N802, N803
            return self.owner._on_frame(nSeq, data)

        def onTimeout(self) -> bool:  # noqa: N802
            return self.owner._on_timeout()

    return _Device
