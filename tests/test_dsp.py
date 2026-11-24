"""Tests du filtrage DSP causal (sans matériel)."""

import numpy as np
import pytest
from scipy.signal import sosfilt

from a2m.core.config import Config
from a2m.core.dsp import (
    MAX_POLE_RADIUS,
    StreamingFilter,
    design_sos,
    magnitude_spectrum,
    max_pole_radius,
    smooth_spectrum_db,
)

FS = 1000.0


def _cfg(n_channels: int = 1, **kw: float) -> Config:
    return Config(fs=FS, n_channels=n_channels, **kw)


def _sine(freq: float, duration_s: float, fs: float = FS, amp: float = 1.0) -> np.ndarray:
    """Sinusoïde mono-voie de forme (n, 1)."""
    t = np.arange(int(duration_s * fs)) / fs
    return (amp * np.sin(2.0 * np.pi * freq * t))[:, np.newaxis]


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


def _gain(freq: float, cfg: Config | None = None) -> float:
    """Gain RMS sortie/entrée en régime établi (la 1re seconde est ignorée)."""
    filt = StreamingFilter(cfg or _cfg())
    sig = _sine(freq, 4.0)
    y = filt.process(sig)
    return _rms(y[1000:]) / _rms(sig[1000:])


# ------------------------------------------------------------------
# Conception et stabilité
# ------------------------------------------------------------------


def test_default_design_is_stable() -> None:
    """Avec 450 Hz près de Nyquist (500 Hz), tous les pôles restent dans le cercle unité."""
    sos = design_sos(_cfg())
    assert sos.shape == (5, 6)  # 4 sections Butterworth + 1 notch
    assert max_pole_radius(sos) < MAX_POLE_RADIUS


def test_long_noise_stays_bounded() -> None:
    """Pas de divergence numérique sur 60 s de bruit blanc."""
    rng = np.random.default_rng(0)
    y = StreamingFilter(_cfg()).process(rng.standard_normal((60_000, 1)))
    assert np.all(np.isfinite(y))
    assert np.max(np.abs(y)) < 10.0


@pytest.mark.parametrize(
    "overrides",
    [
        {"bandpass_high": 500.0},  # = Nyquist
        {"bandpass_high": 600.0},  # au-delà de Nyquist
        {"bandpass_low": 0.0},
        {"bandpass_low": 300.0, "bandpass_high": 200.0},  # bornes inversées
        {"notch_freq": 500.0},
        {"notch_q": 0.0},
        {"bandpass_order": 0},
    ],
)
def test_invalid_parameters_rejected(overrides: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        design_sos(_cfg(**overrides))


def test_ill_conditioned_design_rejected() -> None:
    """Un notch extrêmement sélectif place un pôle trop près du cercle unité."""
    with pytest.raises(ValueError, match="pôle"):
        design_sos(_cfg(notch_q=100_000.0))


def test_parameters_follow_config() -> None:
    """fs, bandes et ordre viennent de la configuration."""
    cfg = Config(fs=2000.0, n_channels=2, bandpass_order=2, bandpass_low=30.0)
    filt = StreamingFilter(cfg)
    assert filt.n_sections == 3  # 2 sections Butterworth + 1 notch
    assert filt.process(np.zeros((10, 2))).shape == (10, 2)


# ------------------------------------------------------------------
# Réponse en fréquence
# ------------------------------------------------------------------


def test_50hz_attenuated() -> None:
    """Le notch supprime le secteur à 50 Hz (atténuation > 40 dB)."""
    assert _gain(50.0) < 0.01


def test_100hz_preserved() -> None:
    """100 Hz, en pleine bande EMG, passe sans atténuation notable (< 0,5 dB)."""
    assert _gain(100.0) == pytest.approx(1.0, abs=0.06)


def test_dc_and_low_frequencies_removed() -> None:
    assert _gain(5.0) < 0.05


def test_near_nyquist_cutoff() -> None:
    """Coupure haute à 450 Hz : 400 Hz passe, 490 Hz est fortement atténué."""
    assert _gain(400.0) > 0.95
    assert _gain(490.0) < 0.05


# ------------------------------------------------------------------
# Continuité du streaming
# ------------------------------------------------------------------


def test_blocks_equal_one_shot() -> None:
    """Résultat identique en traitant par blocs (tailles irrégulières) ou d'un coup."""
    rng = np.random.default_rng(1)
    signal = rng.standard_normal((3000, 4)) + 2.0  # avec décalage continu
    y_once = StreamingFilter(_cfg(4)).process(signal)

    streaming = StreamingFilter(_cfg(4))
    cuts = [0, 1, 50, 51, 137, 1000, 1999, 2500, 3000]
    y_blocks = np.vstack([streaming.process(signal[a:b]) for a, b in zip(cuts, cuts[1:])])

    np.testing.assert_allclose(y_blocks, y_once, rtol=1e-12, atol=1e-12)


def test_empty_block_keeps_state() -> None:
    rng = np.random.default_rng(2)
    signal = rng.standard_normal((200, 1))
    y_once = StreamingFilter(_cfg()).process(signal)

    filt = StreamingFilter(_cfg())
    parts = [filt.process(signal[:100]), filt.process(signal[:0]), filt.process(signal[100:])]
    np.testing.assert_allclose(np.vstack(parts), y_once, rtol=1e-12, atol=1e-12)


def test_channels_have_independent_state() -> None:
    """Chaque voie est filtrée comme si elle était seule."""
    rng = np.random.default_rng(3)
    signal = rng.standard_normal((1500, 4)) + np.array([0.0, 1.0, -3.0, 10.0])
    y_multi = StreamingFilter(_cfg(4)).process(signal)
    for ch in range(4):
        y_single = StreamingFilter(_cfg()).process(signal[:, ch : ch + 1])
        np.testing.assert_allclose(y_multi[:, ch], y_single[:, 0], rtol=1e-12, atol=1e-12)


def test_matches_scipy_reference() -> None:
    """Hors initialisation, la sortie est exactement celle de `sosfilt` (porte vers C)."""
    rng = np.random.default_rng(4)
    signal = rng.standard_normal((800, 1))
    signal[0] = 0.0  # premier échantillon nul : état initial nul, comme sosfilt seul
    filt = StreamingFilter(_cfg())
    expected = sosfilt(filt.sos, signal[:, 0])
    np.testing.assert_allclose(filt.process(signal)[:, 0], expected, rtol=1e-12, atol=1e-12)


# ------------------------------------------------------------------
# Initialisation et remise à zéro
# ------------------------------------------------------------------


def test_dc_offset_gives_no_startup_transient() -> None:
    """Un capteur décalé (ex. 1,65 V) ne produit pas de pic au démarrage."""
    offset = 1.65
    signal = offset + 0.01 * np.random.default_rng(5).standard_normal((500, 1))
    y = StreamingFilter(_cfg()).process(signal)
    assert np.max(np.abs(y)) < 0.1  # sans init en régime établi : pic ≈ offset


def test_reset_restarts_from_scratch() -> None:
    rng = np.random.default_rng(6)
    signal = rng.standard_normal((500, 2)) + 1.0
    filt = StreamingFilter(_cfg(2))
    y1 = filt.process(signal)
    filt.process(rng.standard_normal((300, 2)))  # état quelconque
    filt.reset()
    np.testing.assert_allclose(filt.process(signal), y1, rtol=1e-12, atol=1e-12)


def test_wrong_channel_count_rejected() -> None:
    with pytest.raises(ValueError):
        StreamingFilter(_cfg(4)).process(np.zeros((10, 3)))


# ------------------------------------------------------------------
# Spectre
# ------------------------------------------------------------------


def test_spectrum_peak_and_amplitude() -> None:
    """Une sinusoïde d'amplitude 0,5 à 100 Hz donne un pic à 100 Hz vers −6 dB."""
    x = _sine(100.0, 1.024, amp=0.5)[:, 0]
    freqs, db = magnitude_spectrum(x, FS)
    assert freqs[0] == 0.0 and freqs[-1] == pytest.approx(FS / 2)
    peak = int(np.argmax(db))
    assert freqs[peak] == pytest.approx(100.0, abs=FS / len(x))
    assert db[peak] == pytest.approx(20 * np.log10(0.5), abs=1.5)


def test_spectrum_shows_notch() -> None:
    """Sur un bruit + 50 Hz, le filtre fait baisser la raie à 50 Hz de plus de 30 dB."""
    rng = np.random.default_rng(7)
    raw = 0.05 * rng.standard_normal((4096, 1)) + _sine(50.0, 4.096, amp=0.5)
    filtered = StreamingFilter(_cfg()).process(raw)
    tail = slice(-1024, None)
    freqs, db_raw = magnitude_spectrum(raw[tail, 0], FS)
    _, db_filt = magnitude_spectrum(filtered[tail, 0], FS)
    k = int(np.argmin(np.abs(freqs - 50.0)))
    assert db_raw[k] - db_filt[k] > 30.0


def test_spectrum_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        magnitude_spectrum(np.zeros((10, 2)), FS)


def test_smoothing_reduces_noise_variance_but_keeps_level() -> None:
    """La moyenne exponentielle lisse un spectre de bruit sans décaler son niveau."""
    rng = np.random.default_rng(8)
    avg = None
    for _ in range(60):
        _, db = magnitude_spectrum(0.05 * rng.standard_normal(1024), FS)
        avg = smooth_spectrum_db(avg, db, alpha=0.2)
    assert avg is not None
    assert np.std(avg[10:-10]) < 0.5 * np.std(db[10:-10])
    # Niveau moyen en puissance conservé (à 1,5 dB près).
    mean_power_db = 10 * np.log10(np.mean(10 ** (db / 10)))
    assert 10 * np.log10(np.mean(10 ** (avg / 10))) == pytest.approx(mean_power_db, abs=1.5)


def test_smoothing_restarts_on_none_or_shape_change() -> None:
    new = np.array([-10.0, -20.0])
    np.testing.assert_array_equal(smooth_spectrum_db(None, new, 0.2), new)
    np.testing.assert_array_equal(smooth_spectrum_db(np.zeros(3), new, 0.2), new)
    with pytest.raises(ValueError):
        smooth_spectrum_db(new, new, 0.0)
