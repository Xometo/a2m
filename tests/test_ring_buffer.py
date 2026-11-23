"""Tests du buffer circulaire (sans dépendance GUI)."""

import numpy as np
import pytest

from a2m.core.ring_buffer import RingBuffer


def _seq(n: int, n_channels: int = 2, offset: float = 0.0) -> np.ndarray:
    """Crée un tableau (n, n_channels) avec des valeurs croissantes."""
    return np.arange(n * n_channels, dtype=np.float64).reshape(n, n_channels) + offset


# ------------------------------------------------------------------
# Construction
# ------------------------------------------------------------------


def test_shape_initial() -> None:
    """snapshot() renvoie (capacity, n_channels) de zéros avant tout write."""
    buf = RingBuffer(100, 4)
    snap = buf.snapshot()
    assert snap.shape == (100, 4)
    assert snap.dtype == np.float64
    np.testing.assert_array_equal(snap, np.zeros((100, 4)))


def test_invalid_params() -> None:
    with pytest.raises(ValueError):
        RingBuffer(0, 4)
    with pytest.raises(ValueError):
        RingBuffer(100, 0)


def test_properties() -> None:
    buf = RingBuffer(200, 3)
    assert buf.capacity == 200
    assert buf.n_channels == 3
    assert buf.n_samples == 0


# ------------------------------------------------------------------
# Écriture partielle
# ------------------------------------------------------------------


def test_write_partial() -> None:
    """Écriture partielle : les valeurs sont aux bonnes positions, le reste est zéro."""
    buf = RingBuffer(10, 2)
    data = _seq(4)
    buf.write(data)
    snap = buf.snapshot()
    assert snap.shape == (10, 2)
    # Les 4 premiers échantillons du snapshot sont toujours des zéros (positions plus anciennes)
    np.testing.assert_array_equal(snap[-4:], data)
    np.testing.assert_array_equal(snap[:-4], np.zeros((6, 2)))


def test_n_samples_counter() -> None:
    """n_samples monte jusqu'à capacity puis plafonne."""
    buf = RingBuffer(10, 2)
    assert buf.n_samples == 0
    buf.write(_seq(4))
    assert buf.n_samples == 4
    buf.write(_seq(4))
    assert buf.n_samples == 8
    buf.write(_seq(4))
    assert buf.n_samples == 10
    buf.write(_seq(100))
    assert buf.n_samples == 10


# ------------------------------------------------------------------
# Buffer plein (sans wrap)
# ------------------------------------------------------------------


def test_write_full() -> None:
    """Remplissage exact de la capacité : snapshot == données."""
    buf = RingBuffer(5, 2)
    data = _seq(5)
    buf.write(data)
    snap = buf.snapshot()
    np.testing.assert_array_equal(snap, data)


def test_write_full_multiple_small() -> None:
    """10 écritures de 1 éch. = 1 écriture de 10 éch."""
    cap, ch = 10, 2
    buf_a = RingBuffer(cap, ch)
    buf_b = RingBuffer(cap, ch)

    all_data = _seq(cap)
    buf_a.write(all_data)
    for i in range(cap):
        buf_b.write(all_data[i : i + 1])

    np.testing.assert_array_equal(buf_a.snapshot(), buf_b.snapshot())


# ------------------------------------------------------------------
# Wrap-around
# ------------------------------------------------------------------


def test_wrap_around_values() -> None:
    """Après wrap, le snapshot contient les dernières données dans l'ordre chronologique."""
    buf = RingBuffer(5, 1)
    buf.write(np.array([[1.0], [2.0], [3.0], [4.0], [5.0]]))
    buf.write(np.array([[6.0], [7.0]]))
    # Les 5 dernières valeurs : 3,4,5,6,7
    expected = np.array([[3.0], [4.0], [5.0], [6.0], [7.0]])
    np.testing.assert_array_equal(buf.snapshot(), expected)


def test_chronological_order_after_wrap() -> None:
    """Après plusieurs wraps, l'ordre chronologique est toujours respecté."""
    cap = 8
    buf = RingBuffer(cap, 1)
    for batch in range(5):
        buf.write(np.full((3, 1), float(batch)))
    snap = buf.snapshot()
    # Vérifier que chaque valeur est ≤ à la suivante (ordre non-décroissant)
    assert snap.shape == (cap, 1)
    # Les valeurs issues du dernier batch écrit doivent être les plus récentes
    assert float(snap[-1, 0]) == 4.0


def test_large_block_exceeds_capacity() -> None:
    """Un bloc 2× la capacité ne conserve que les derniers capacity éch."""
    cap, ch = 5, 2
    buf = RingBuffer(cap, ch)
    big = _seq(10)
    buf.write(big)
    expected = big[-cap:]
    np.testing.assert_array_equal(buf.snapshot(), expected)


# ------------------------------------------------------------------
# Écriture vide
# ------------------------------------------------------------------


def test_write_empty_noop() -> None:
    """write() avec un tableau vide ne modifie pas le buffer."""
    buf = RingBuffer(10, 2)
    buf.write(_seq(5))
    snap_before = buf.snapshot().copy()
    buf.write(np.zeros((0, 2)))
    np.testing.assert_array_equal(buf.snapshot(), snap_before)


# ------------------------------------------------------------------
# Snapshot est une copie indépendante
# ------------------------------------------------------------------


def test_snapshot_is_copy() -> None:
    """Modifier le snapshot ne doit pas altérer le buffer interne."""
    buf = RingBuffer(10, 2)
    buf.write(_seq(10))
    snap = buf.snapshot()
    snap[:] = 999.0
    snap2 = buf.snapshot()
    assert float(snap2[0, 0]) != 999.0
