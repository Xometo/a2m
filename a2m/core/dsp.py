"""Filtrage DSP causal multi-voies pour signaux EMG en streaming.

Chaîne : passe-bande Butterworth (SOS) puis notch secteur (iirnotch → SOS).
Tout est causal (`sosfilt` avec état `zi`), donc transposable tel quel en C
sur l'ESP32 : une cascade de biquads en forme directe II transposée.
"""

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, iirnotch, sos2zpk, sosfilt, sosfilt_zi, tf2sos

from a2m.core.config import Config

# Marge de stabilité : rayon maximal toléré pour un pôle. Au-delà, le filtre
# est théoriquement stable mais trop sensible à la quantification (float32 en C).
MAX_POLE_RADIUS: float = 0.9999


def design_sos(config: Config) -> npt.NDArray[np.float64]:
    """Conçoit la cascade SOS passe-bande + notch à partir de la configuration.

    Parameters
    ----------
    config:
        Utilise `fs`, `bandpass_low`, `bandpass_high`, `bandpass_order`,
        `notch_freq` et `notch_q`.

    Returns
    -------
    Tableau (n_sections, 6) : sections du passe-bande suivies de celle du notch.

    Raises
    ------
    ValueError
        Si les fréquences sont incohérentes (hors ]0, fs/2[, bornes inversées),
        si l'ordre ou le facteur Q sont invalides, ou si un pôle dépasse
        `MAX_POLE_RADIUS`.
    """
    nyquist = config.fs / 2.0
    low, high = config.bandpass_low, config.bandpass_high
    if not 0.0 < low < high < nyquist:
        raise ValueError(
            f"Passe-bande invalide : il faut 0 < {low} < {high} < Nyquist ({nyquist} Hz)."
        )
    if not 0.0 < config.notch_freq < nyquist:
        raise ValueError(f"Notch à {config.notch_freq} Hz hors de ]0, {nyquist}[ Hz.")
    if config.bandpass_order < 1:
        raise ValueError(f"Ordre du passe-bande invalide : {config.bandpass_order}.")
    if config.notch_q <= 0.0:
        raise ValueError(f"Facteur Q du notch invalide : {config.notch_q}.")

    sos_bp = butter(
        config.bandpass_order, [low, high], btype="bandpass", fs=config.fs, output="sos"
    )
    b_notch, a_notch = iirnotch(config.notch_freq, config.notch_q, fs=config.fs)
    sos = np.vstack([sos_bp, tf2sos(b_notch, a_notch)]).astype(np.float64)

    radius = max_pole_radius(sos)
    if radius >= MAX_POLE_RADIUS:
        raise ValueError(
            f"Filtre instable ou mal conditionné : pôle de rayon {radius:.6f} "
            f"(limite {MAX_POLE_RADIUS}). Éloigner la coupure haute de Nyquist "
            "ou réduire l'ordre / le Q."
        )
    return sos


def max_pole_radius(sos: npt.NDArray[np.float64]) -> float:
    """Module du pôle le plus proche du cercle unité (< 1 ⇔ filtre stable)."""
    _, poles, _ = sos2zpk(sos)
    return float(np.max(np.abs(poles)))


class StreamingFilter:
    """Passe-bande Butterworth + notch IIR, causal, multi-voies.

    L'état `zi` (n_sections, 2, n_channels) est conservé entre les appels à
    `process()` : filtrer un signal par blocs ou d'un seul tenant donne le
    même résultat, quel que soit le découpage.

    Au premier bloc (et après `reset()`), l'état est initialisé en régime
    établi sur la première valeur de chaque voie (`sosfilt_zi`). Un capteur
    avec un décalage continu (ex. MyoWare centré sur Vcc/2) ne produit ainsi
    pas de grand transitoire au démarrage.
    """

    def __init__(self, config: Config) -> None:
        self._sos = design_sos(config)
        self._n_channels = config.n_channels
        self._zi_unit = sosfilt_zi(self._sos)  # (n_sections, 2), pour une entrée unité
        self._zi: npt.NDArray[np.float64] | None = None

    # ------------------------------------------------------------------
    # Propriétés
    # ------------------------------------------------------------------

    @property
    def sos(self) -> npt.NDArray[np.float64]:
        """Copie des coefficients SOS (n_sections, 6)."""
        return self._sos.copy()

    @property
    def n_sections(self) -> int:
        """Nombre de sections SOS (passe-bande + notch)."""
        return self._sos.shape[0]

    @property
    def n_channels(self) -> int:
        """Nombre de voies filtrées."""
        return self._n_channels

    @property
    def max_pole_radius(self) -> float:
        """Rayon du pôle le plus proche du cercle unité."""
        return max_pole_radius(self._sos)

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------

    def process(self, block: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Filtre un bloc et met à jour l'état interne.

        Parameters
        ----------
        block:
            Tableau (n, n_channels).

        Returns
        -------
        Tableau (n, n_channels) filtré, en float64.

        Raises
        ------
        ValueError
            Si le bloc n'a pas la forme (n, n_channels).
        """
        x = np.asarray(block, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self._n_channels:
            raise ValueError(f"Bloc de forme {x.shape} ; attendu (n, {self._n_channels}).")
        if len(x) == 0:
            return x.copy()
        if self._zi is None:
            self._zi = self._zi_unit[:, :, np.newaxis] * x[0][np.newaxis, np.newaxis, :]
        y, self._zi = sosfilt(self._sos, x, axis=0, zi=self._zi)
        return y

    def reset(self) -> None:
        """Oublie l'état : le prochain bloc réinitialise le régime établi.

        À appeler au début de chaque nouvelle acquisition.
        """
        self._zi = None


def magnitude_spectrum(
    x: npt.NDArray[np.float64], fs: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Spectre d'amplitude en dB d'un signal mono-voie (fenêtre de Hann).

    La moyenne est retirée avant la FFT pour que la composante continue ne
    masque pas le reste du spectre.

    Parameters
    ----------
    x:
        Signal 1D (au moins 2 échantillons).
    fs:
        Fréquence d'échantillonnage en Hz.

    Returns
    -------
    (freqs, amplitude_db) : fréquences de 0 à fs/2 et amplitude en dB
    (20·log10, référence 1 unité ; une sinusoïde d'amplitude A donne ≈ 20·log10(A)).
    """
    signal = np.asarray(x, dtype=np.float64)
    if signal.ndim != 1 or len(signal) < 2:
        raise ValueError(f"Signal 1D d'au moins 2 échantillons attendu, reçu {signal.shape}.")
    window = np.hanning(len(signal))
    spectrum = np.fft.rfft((signal - signal.mean()) * window)
    # Normalisation : amplitude crête d'une sinusoïde (gain cohérent de la fenêtre).
    amplitude = 2.0 * np.abs(spectrum) / window.sum()
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fs)
    return freqs, 20.0 * np.log10(np.maximum(amplitude, 1e-12))


def smooth_spectrum_db(
    previous_db: npt.NDArray[np.float64] | None,
    new_db: npt.NDArray[np.float64],
    alpha: float,
) -> npt.NDArray[np.float64]:
    """Moyenne exponentielle de spectres en dB, calculée sur la puissance.

    Réduit la variance d'une FFT de bruit (≈ ±10 dB par case) sans perdre de
    résolution fréquentielle, contrairement à un découpage de Welch : utile
    pour voir un notch étroit. Moyenner en puissance (et non en dB) évite de
    biaiser le niveau vers le bas.

    Parameters
    ----------
    previous_db:
        Moyenne précédente, ou None pour (re)démarrer.
    new_db:
        Nouveau spectre en dB (même grille de fréquences).
    alpha:
        Poids du nouveau spectre, dans ]0, 1] (1 = pas de moyenne).
    """
    if not 0.0 < alpha <= 1.0:
        raise ValueError(f"alpha doit être dans ]0, 1], reçu {alpha}.")
    new = np.asarray(new_db, dtype=np.float64)
    if previous_db is None or np.shape(previous_db) != new.shape:
        return new.copy()
    power = (1.0 - alpha) * 10.0 ** (np.asarray(previous_db) / 10.0) + alpha * 10.0 ** (new / 10.0)
    return 10.0 * np.log10(power)
