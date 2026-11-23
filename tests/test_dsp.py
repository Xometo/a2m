"""Tests du filtrage DSP causal (sans matériel)."""

import numpy as np

from a2m.core.config import Config
from a2m.core.dsp import StreamingFilter


def _cfg(**kw) -> Config:
    return Config(fs=1000.0, n_channels=1, **kw)


def _sine(freq: float, duration_s: float, fs: float, n_channels: int = 1) -> np.ndarray:
    """Génère un signal sinusoïdal (n_samples, n_channels)."""
    t = np.arange(int(duration_s * fs)) / fs
    wave = np.sin(2.0 * np.pi * freq * t)
    return np.tile(wave[:, np.newaxis], (1, n_channels))


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x**2)))


# ------------------------------------------------------------------
# Construction
# ------------------------------------------------------------------


def test_sos_shape() -> None:
    """Le SOS comporte des sections valides (6 colonnes, au moins 1 section)."""
    filt = StreamingFilter(_cfg())
    assert filt.n_sections >= 1
    # Vérification interne via la propriété
    assert filt.n_sections == filt._sos.shape[0]
    assert filt._sos.shape[1] == 6


def test_initial_state_zero() -> None:
    filt = StreamingFilter(_cfg())
    assert np.all(filt._zi == 0.0)


# ------------------------------------------------------------------
# Atténuation hors bande
# ------------------------------------------------------------------


def test_dc_removed() -> None:
    """Un signal DC doit être éliminé par le passe-bande."""
    filt = StreamingFilter(_cfg())
    dc = np.ones((2000, 1))
    y = filt.process(dc)
    # Après stabilisation (dernière moitié), la sortie doit être quasi nulle
    assert _rms(y[1000:]) < 0.01


def test_lowfreq_attenuated() -> None:
    """10 Hz est bien en dessous de la fréquence de coupure basse (20 Hz)."""
    filt = StreamingFilter(_cfg())
    sig = _sine(10.0, 3.0, 1000.0)
    y = filt.process(sig)
    ratio = _rms(y[2000:]) / _rms(sig[2000:])
    assert ratio < 0.25, f"ratio={ratio:.3f} ; 10 Hz devrait être fortement atténué"


def test_passband_passes() -> None:
    """Un signal à 150 Hz (milieu de bande) doit traverser sans forte atténuation."""
    filt = StreamingFilter(_cfg())
    sig = _sine(150.0, 3.0, 1000.0)
    y = filt.process(sig)
    ratio = _rms(y[2000:]) / _rms(sig[2000:])
    assert ratio > 0.7, f"ratio={ratio:.3f} ; 150 Hz devrait peu être atténué"


def test_notch_attenuates_50hz() -> None:
    """Le notch à 50 Hz doit fortement atténuer un signal pur à 50 Hz."""
    filt = StreamingFilter(_cfg())
    sig = _sine(50.0, 3.0, 1000.0)
    y = filt.process(sig)
    ratio = _rms(y[2000:]) / _rms(sig[2000:])
    assert ratio < 0.10, f"ratio={ratio:.3f} ; 50 Hz devrait être fortement atténué par le notch"


# ------------------------------------------------------------------
# Continuité du streaming
# ------------------------------------------------------------------


def test_streaming_equals_batch() -> None:
    """Filtrage par blocs avec transfert d'état = filtrage d'un seul bloc."""
    cfg = Config(fs=1000.0, n_channels=2)
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((1000, 2))

    # Batch
    f_batch = StreamingFilter(cfg)
    y_batch = f_batch.process(signal)

    # Streaming : 10 blocs de 100
    f_stream = StreamingFilter(cfg)
    parts = [f_stream.process(signal[i : i + 100]) for i in range(0, 1000, 100)]
    y_stream = np.vstack(parts)

    np.testing.assert_allclose(y_batch, y_stream, rtol=1e-10, atol=1e-12)


def test_state_carried_between_blocks() -> None:
    """Deux demi-blocs successifs produisent le même résultat qu'un seul bloc."""
    cfg = Config(fs=1000.0, n_channels=1)
    rng = np.random.default_rng(42)
    sig = rng.standard_normal((200, 1))

    f1 = StreamingFilter(cfg)
    y_full = f1.process(sig)

    f2 = StreamingFilter(cfg)
    y_a = f2.process(sig[:100])
    y_b = f2.process(sig[100:])

    np.testing.assert_allclose(np.vstack([y_a, y_b]), y_full, rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------
# Multi-voies
# ------------------------------------------------------------------


def test_multichannel_independent() -> None:
    """Chaque voie est filtrée indépendamment des autres."""
    cfg_4ch = Config(fs=1000.0, n_channels=4)
    cfg_1ch = Config(fs=1000.0, n_channels=1)

    freqs = [30.0, 100.0, 200.0, 300.0]
    duration = 2.0
    t = np.arange(int(duration * 1000)) / 1000.0
    signal = np.column_stack([np.sin(2.0 * np.pi * f * t) for f in freqs])

    f_multi = StreamingFilter(cfg_4ch)
    y_multi = f_multi.process(signal)

    for ch in range(4):
        f_single = StreamingFilter(cfg_1ch)
        y_single = f_single.process(signal[:, ch : ch + 1])
        np.testing.assert_allclose(y_multi[:, ch], y_single[:, 0], rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------
# Remise à zéro
# ------------------------------------------------------------------


def test_reset_gives_same_output() -> None:
    """Après reset, filtrer le même signal produit les mêmes sorties."""
    cfg = Config(fs=1000.0, n_channels=2)
    rng = np.random.default_rng(7)
    sig = rng.standard_normal((500, 2))

    filt = StreamingFilter(cfg)
    y1 = filt.process(sig)

    filt.reset()
    y2 = filt.process(sig)

    np.testing.assert_allclose(y1, y2, rtol=1e-14, atol=1e-14)


def test_reset_clears_state() -> None:
    """reset() remet effectivement zi à zéro."""
    filt = StreamingFilter(_cfg())
    filt.process(np.ones((100, 1)))  # accumule un état non nul
    assert not np.all(filt._zi == 0.0)
    filt.reset()
    assert np.all(filt._zi == 0.0)


# ------------------------------------------------------------------
# Paramétrage via Config
# ------------------------------------------------------------------


def test_custom_config() -> None:
    """Le filtre s'adapte aux paramètres de Config."""
    cfg = Config(fs=2000.0, n_channels=2, bandpass_low=30.0, bandpass_high=400.0, notch_freq=50.0)
    filt = StreamingFilter(cfg)
    sig = np.random.default_rng(0).standard_normal((100, 2))
    y = filt.process(sig)
    assert y.shape == (100, 2)
