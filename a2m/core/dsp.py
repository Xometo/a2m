"""Filtrage DSP causal multi-voies pour signaux EMG en streaming."""

import numpy as np
import numpy.typing as npt
from scipy.signal import butter, iirnotch, sosfilt, tf2sos

from a2m.core.config import Config


class StreamingFilter:
    """Passe-bande Butterworth + notch IIR, causal, multi-voies.

    L'état zi est conservé entre les appels à process() pour assurer la
    continuité de phase entre blocs consécutifs (streaming).

    Chaîne appliquée à chaque voie :
      Butterworth bandpass N=4 (bandpass_low – bandpass_high Hz)
      → notch IIR Q=notch_q (notch_freq Hz)
    """

    def __init__(self, config: Config) -> None:
        self._sos = self._build_sos(config)
        self._n_channels = config.n_channels
        self._zi = np.zeros((self._sos.shape[0], 2, self._n_channels))

    # ------------------------------------------------------------------
    # Propriétés
    # ------------------------------------------------------------------

    @property
    def n_sections(self) -> int:
        """Nombre de sections SOS (passe-bande + notch)."""
        return self._sos.shape[0]

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------

    def process(self, block: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Filtre un bloc et met à jour l'état interne.

        Parameters
        ----------
        block:
            Tableau (n, n_channels) en float64.

        Returns
        -------
        Tableau (n, n_channels) filtré.
        """
        output = np.empty_like(block)
        for ch in range(self._n_channels):
            y, self._zi[:, :, ch] = sosfilt(self._sos, block[:, ch], zi=self._zi[:, :, ch])
            output[:, ch] = y
        return output

    def reset(self) -> None:
        """Remet l'état du filtre à zéro.

        À appeler au début de chaque nouvelle acquisition ou lors du
        basculement brut ↔ filtré pour éviter une discontinuité dans
        l'affichage.
        """
        self._zi[:] = 0.0

    # ------------------------------------------------------------------
    # Construction du filtre
    # ------------------------------------------------------------------

    @staticmethod
    def _build_sos(config: Config) -> npt.NDArray[np.float64]:
        """Conçoit la chaîne SOS à partir des paramètres de Config."""
        sos_bp = butter(
            4,
            [config.bandpass_low, config.bandpass_high],
            btype="bandpass",
            fs=config.fs,
            output="sos",
        )
        b_notch, a_notch = iirnotch(config.notch_freq, config.notch_q, fs=config.fs)
        sos_notch = tf2sos(b_notch, a_notch)
        return np.vstack([sos_bp, sos_notch]).astype(np.float64)
