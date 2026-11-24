"""Configuration unique de l'application A2M."""

from dataclasses import dataclass, field


@dataclass
class Config:
    """Paramètres globaux partagés par tous les modules.

    Tous les modules reçoivent une instance de Config ; aucune valeur
    n'est codée en dur dans les modules individuels.
    """

    # Acquisition
    fs: float = 1000.0
    n_channels: int = 4
    channel_names: list[str] = field(default_factory=lambda: ["ch1", "ch2", "ch3", "ch4"])

    # Filtre DSP
    bandpass_low: float = 20.0
    bandpass_high: float = 450.0
    bandpass_order: int = 4  # ordre Butterworth (la cascade SOS a `ordre` sections)
    notch_freq: float = 50.0
    notch_q: float = 30.0

    # Fenêtrage glissant
    window_ms: float = 200.0
    step_ms: float = 50.0

    # Affichage
    display_window_s: float = 5.0
    theme: str = "system"  # "dark", "light" ou "system" (suit le système)
    ui_refresh_ms: int = 33  # période de rafraîchissement des courbes (~30 fps)
    acquisition_block_size: int = 50  # échantillons par bloc émis par le thread
    spectrum_n_fft: int = 1024  # échantillons analysés par le spectre (~1 s à 1 kHz)
    spectrum_refresh_ms: int = 250  # période de rafraîchissement du spectre
    spectrum_smoothing: float = 0.2  # poids de la nouvelle FFT dans la moyenne (1 = aucune)

    @property
    def window_samples(self) -> int:
        """Taille de la fenêtre en échantillons."""
        return int(self.window_ms * self.fs / 1000)

    @property
    def step_samples(self) -> int:
        """Pas du fenêtrage en échantillons."""
        return int(self.step_ms * self.fs / 1000)
