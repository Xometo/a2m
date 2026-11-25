"""Tests des features EMG et du fenêtrage glissant en flux."""

import numpy as np
import pytest

from a2m.core.features import (
    FeatureExtractor,
    compute_features,
    feature_names,
    window_samples,
)


def test_feature_names_order() -> None:
    assert feature_names(["a", "b"]) == [
        "a_rms", "a_mav", "a_zc", "a_wl", "b_rms", "b_mav", "b_zc", "b_wl",
    ]  # fmt: skip


def test_window_samples() -> None:
    assert window_samples(200, 1000) == 200
    assert window_samples(50, 1000) == 50
    assert window_samples(200, 500) == 100
    assert window_samples(0.1, 1000) == 1


def test_known_values_single_window() -> None:
    x = np.array([[1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])  # (W=4, 2 voies)
    f = compute_features(x, zc_threshold=0.5)
    # voie 1 : RMS 1, MAV 1, 3 passages par zéro (écart 2 ≥ 0,5), WL 6
    np.testing.assert_allclose(f[:4], [1.0, 1.0, 3.0, 6.0])
    # voie 2 : signal nul
    np.testing.assert_allclose(f[4:], [0.0, 0.0, 0.0, 0.0])


def test_zc_threshold_ignores_small_crossings() -> None:
    x = np.array([[0.01], [-0.01], [0.01], [-0.01]])
    assert compute_features(x, zc_threshold=0.05)[2] == 0
    assert compute_features(x, zc_threshold=0.01)[2] == 3


def test_compute_features_rejects_bad_shape() -> None:
    with pytest.raises(ValueError):
        compute_features(np.zeros((3, 2, 1)), 0.0)


def _reference(signal: np.ndarray, window: int, step: int, thr: float) -> np.ndarray:
    ends = range(window - 1, len(signal), step)
    return np.array([compute_features(signal[e - window + 1 : e + 1], thr) for e in ends])


def test_extractor_whole_signal_matches_reference() -> None:
    rng = np.random.default_rng(0)
    signal = rng.normal(size=(1000, 3))
    feats, ends = FeatureExtractor(200, 50, 3, 0.1).push(signal)
    np.testing.assert_array_equal(ends, np.arange(199, 1000, 50))
    np.testing.assert_allclose(feats, _reference(signal, 200, 50, 0.1))


@pytest.mark.parametrize("block", [1, 7, 50, 333])
def test_extractor_block_size_has_no_influence(block: int) -> None:
    """Prédiction en direct (petits blocs) = entraînement (session entière)."""
    rng = np.random.default_rng(1)
    signal = rng.normal(size=(1234, 4))
    whole, whole_ends = FeatureExtractor(200, 50, 4, 0.05).push(signal)
    ext = FeatureExtractor(200, 50, 4, 0.05)
    parts = [ext.push(signal[i : i + block]) for i in range(0, len(signal), block)]
    feats = np.vstack([p[0] for p in parts])
    ends = np.concatenate([p[1] for p in parts])
    np.testing.assert_array_equal(ends, whole_ends)
    np.testing.assert_allclose(feats, whole)
    assert ext.n_seen == len(signal)


def test_extractor_short_input_and_reset() -> None:
    ext = FeatureExtractor(100, 25, 1, 0.0)
    feats, ends = ext.push(np.zeros((99, 1)))
    assert feats.shape == (0, 4) and len(ends) == 0
    feats, ends = ext.push(np.zeros((1, 1)))
    assert list(ends) == [99]
    ext.reset()
    assert ext.n_seen == 0
    assert len(ext.push(np.zeros((99, 1)))[1]) == 0


def test_extractor_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        FeatureExtractor(1, 1, 1, 0.0)
    with pytest.raises(ValueError):
        FeatureExtractor(10, 5, 2, 0.0).push(np.zeros((5, 3)))
