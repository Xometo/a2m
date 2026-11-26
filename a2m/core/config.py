"""Configuration unique de l'application A2M."""

from dataclasses import dataclass, field
from pathlib import Path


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

    # Source MuscleBIT (API PLUX)
    muscle_bit_address: str = ""  # vide = recherche du seul appareil visible (~10 s)
    muscle_bit_ports: list[int] = field(default_factory=lambda: [1, 2, 3, 4])  # A1..A4
    muscle_bit_timeout_s: float = 2.0  # sans donnée pendant ce délai : connexion perdue
    plux_dir: Path = Path("vendor/plux")  # plux.pyd + DLL FT4222 (relatif au dossier courant)

    # Filtre DSP
    bandpass_low: float = 20.0
    bandpass_high: float = 450.0
    bandpass_order: int = 4  # ordre Butterworth (la cascade SOS a `ordre` sections)
    notch_freq: float = 50.0
    notch_q: float = 30.0

    # Protocole d'enregistrement guidé
    # Gestes demandés. La classe « repos » vient des phases de repos entre les
    # gestes (3 s par essai) : inutile de la demander aussi comme geste.
    gestures: list[str] = field(
        default_factory=lambda: ["main_ouverte", "main_fermee", "pince", "pointer"]
    )
    rest_label: str = "repos"  # étiquette des phases de repos entre les gestes
    protocol_gesture_s: float = 4.0  # durée de maintien d'un geste
    protocol_rest_s: float = 3.0  # repos entre deux gestes
    protocol_lead_in_s: float = 3.0  # repos initial avant le premier geste
    protocol_countdown_s: float = 3.0  # compte à rebours affiché à la fin du repos
    protocol_reps: int = 5  # répétitions de chaque geste
    protocol_shuffle: bool = False  # ordre aléatoire à chaque tour
    transition_pre_s: float = 0.25  # marge invalide avant un changement de consigne
    transition_post_s: float = 0.5  # marge invalide après (temps de réaction)
    sessions_dir: Path = Path("data/sessions")  # relatif au dossier courant
    # Objectif avant entraînement (validation par session crédible) : au moins
    # N sessions, sur au moins M jours différents, chaque geste dans chacune.
    min_sessions_for_training: int = 3
    min_session_days: int = 2

    # Mapping geste → doigts
    mapping_path: Path = Path("models/mapping.json")  # relatif au dossier courant
    # Modèle 3D articulé de la main (Brunel Hand, préparé par scripts/fetch_hand_model.py)
    hand_model_path: Path = Path("assets/hand/brunel_right.npz")

    # Fenêtrage glissant
    window_ms: float = 200.0
    step_ms: float = 50.0

    # Features et entraînement
    # Seuil des passages par zéro (ZC), dans l'unité du signal filtré (mV pour
    # le MuscleBIT) : au-dessus du bruit de fond, bien en dessous d'une contraction.
    zc_threshold_mv: float = 0.01
    classifier: str = "lda"  # "lda" ou "svm" (SVM linéaire)
    svm_c: float = 1.0  # régularisation du SVM linéaire
    models_dir: Path = Path("models")  # relatif au dossier courant
    # Estimation par geste (tableau de bord) : rappel LOSO au-dessus duquel un
    # geste est jugé fiable, en dessous duquel il est jugé fragile.
    gesture_reliable: float = 0.9
    gesture_fragile: float = 0.75
    export_dir: Path = Path("export")  # fichiers C pour l'ESP32 (relatif au dossier courant)

    # Prédiction en direct
    vote_size: int = 5  # prédictions dans le vote majoritaire (5 × 50 ms = 250 ms)
    finger_travel_s: float = 0.3  # durée d'une course complète d'un doigt (0 = instantané)
    prediction_history_s: float = 10.0  # durée de la bande chronologique

    # Affichage
    display_window_s: float = 5.0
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
