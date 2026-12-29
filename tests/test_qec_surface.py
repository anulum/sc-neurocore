# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Rotated surface code: its stabilisers, its decoder and its estimate

"""The stabilisers form the rotated surface code, and the decoder corrects every minority of flips."""

from __future__ import annotations

from itertools import product

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.quantum.qec import SurfaceCodeShield


def _matrix(stabilisers: list[list[int]], n_data: int) -> npt.NDArray[np.uint8]:
    """Return one row for each stabiliser with a 1 at every data bit that it compares."""
    rows = np.zeros((len(stabilisers), n_data), dtype=np.uint8)
    for row, bits in zip(rows, stabilisers, strict=True):
        row[bits] = 1
    return rows


def _rank(rows: npt.NDArray[np.uint8]) -> int:
    """Return the rank over the field with two elements."""
    left = rows.copy()
    rank = 0
    for column in range(left.shape[1]):
        holders = np.flatnonzero(left[rank:, column]) + rank
        if holders.size == 0:
            continue
        left[[rank, holders[0]]] = left[[holders[0], rank]]
        others = np.flatnonzero(left[:, column])
        left[others[others != rank]] ^= left[rank]
        rank += 1
        if rank == left.shape[0]:
            break
    return rank


def _all_patterns() -> npt.NDArray[np.uint8]:
    """Return every pattern of nine bits as one stream of 512 lattices."""
    return np.array(list(product((0, 1), repeat=9)), dtype=np.uint8).T[np.newaxis]


@pytest.mark.parametrize("distance", [2, 4, 1, -3])
def test_a_distance_that_the_lattice_does_not_have_is_refused(distance: int) -> None:
    """An even distance and one below 3 are refused with the reason."""
    with pytest.raises(ValueError, match="distance must be odd >= 3"):
        SurfaceCodeShield(distance=distance)


def test_the_smallest_lattice_has_the_known_stabilisers() -> None:
    """Distance 3 has two squares and two pairs of each kind, at the places of the 17 qubit code."""
    shield = SurfaceCodeShield(distance=3)

    assert shield.x_stabilizers == [[0, 1, 3, 4], [4, 5, 7, 8], [1, 2], [6, 7]]
    assert shield.z_stabilizers == [[1, 2, 4, 5], [3, 4, 6, 7], [0, 3], [5, 8]]


@pytest.mark.parametrize("distance", [3, 5, 7])
def test_all_stabilisers_can_be_measured_together(distance: int) -> None:
    """They are independent, one less than the data bits, and overlap in an even number of them."""
    shield = SurfaceCodeShield(distance=distance)
    x_rows = _matrix(shield.x_stabilizers, shield.n_data)
    z_rows = _matrix(shield.z_stabilizers, shield.n_data)

    assert len(x_rows) == len(z_rows) == (distance**2 - 1) // 2
    assert _rank(x_rows) == _rank(z_rows) == (distance**2 - 1) // 2
    assert not np.any(x_rows.astype(np.int64) @ z_rows.T.astype(np.int64) % 2)
    assert np.all(x_rows.any(axis=0)) and np.all(z_rows.any(axis=0))


@pytest.mark.parametrize("kind", ["x", "z"])
def test_the_smallest_undetected_error_has_as_many_flips_as_the_distance(kind: str) -> None:
    """An error that no stabiliser sees and that is no product of stabilisers needs three flips."""
    shield = SurfaceCodeShield(distance=3)
    x_rows = _matrix(shield.x_stabilizers, 9)
    z_rows = _matrix(shield.z_stabilizers, 9)
    seeing, harmless = (z_rows, x_rows) if kind == "x" else (x_rows, z_rows)
    patterns = _all_patterns()[0].T

    unseen = patterns[~np.any(patterns.astype(np.int64) @ seeing.T % 2, axis=1)]
    logical = [row for row in unseen if _rank(np.vstack([harmless, row])) == 5]

    assert min(int(row.sum()) for row in logical) == 3


@pytest.mark.parametrize("bit", [0, 1])
def test_every_pattern_of_flips_decodes_to_the_majority(bit: int) -> None:
    """Up to four flips of nine data bits are corrected, whichever they are; five are not."""
    shield = SurfaceCodeShield(distance=3)
    flips = _all_patterns()

    decoded = shield.decode(shield.encode(np.full((1, 512), bit, dtype=np.uint8)) ^ flips)

    np.testing.assert_array_equal(decoded[0] != bit, flips[0].sum(axis=0) > 4)


def test_a_larger_lattice_corrects_twelve_flips() -> None:
    """At distance 5 any twelve of the 25 data bits of a bit may be wrong."""
    shield = SurfaceCodeShield(distance=5)
    generator = np.random.default_rng(3)
    bits = generator.integers(0, 2, size=(2, 200), dtype=np.uint8)
    copies = shield.encode(bits)
    assert copies.shape == (2, 25, 200)
    order = np.argsort(generator.random(copies.shape), axis=1)

    copies ^= (order < 12).astype(np.uint8)

    np.testing.assert_array_equal(shield.decode(copies), bits)


@pytest.mark.parametrize("flipped", range(9))
def test_one_flip_shows_at_the_stabilisers_that_hold_it(flipped: int) -> None:
    """Clean copies have no syndrome; a flip shows at its own stabilisers and nowhere else."""
    shield = SurfaceCodeShield(distance=3)
    copies = shield.encode(np.array([[0, 1, 1]], dtype=np.uint8))
    assert not any(np.any(syndromes) for syndromes in shield.measure_syndrome(copies))

    copies[0, flipped, 1] ^= 1

    for syndromes, stabilisers in zip(
        shield.measure_syndrome(copies), (shield.x_stabilizers, shield.z_stabilizers), strict=True
    ):
        assert syndromes.dtype == np.uint8
        assert syndromes.shape == (1, 4, 3)
        np.testing.assert_array_equal(syndromes[0, :, 1], [flipped in bits for bits in stabilisers])
        assert not np.any(syndromes[0][:, [0, 2]])


@pytest.mark.parametrize("distance", [3, 5])
@pytest.mark.parametrize("rate", [0.001, 0.02, 0.1, 0.25])
def test_the_estimate_is_the_rate_of_the_flips(distance: int, rate: float) -> None:
    """The estimate finds the share of the bits that were flipped in this sample.

    Over twelve seeds it lies within 1.5 per cent of that share at every rate. The
    given rate itself is met only as well as the sample meets it, which is 4 per cent
    for the 900 flips at the lowest rate.
    """
    shield = SurfaceCodeShield(distance=distance)
    copies = shield.encode(np.zeros((1, 100_000), dtype=np.uint8))
    copies ^= (np.random.default_rng(11).random(copies.shape) < rate).astype(np.uint8)

    estimate = shield.get_error_rate(*shield.measure_syndrome(copies))

    assert estimate == pytest.approx(float(copies.mean()), rel=0.03)


def test_the_estimate_stays_between_no_flip_and_one_half() -> None:
    """No syndrome means no flip, and data bits without any relation mean one half."""
    shield = SurfaceCodeShield(distance=3)
    clean = shield.measure_syndrome(shield.encode(np.ones((2, 50), dtype=np.uint8)))
    assert shield.get_error_rate(*clean) == 0.0

    every_pattern_once = shield.measure_syndrome(_all_patterns())
    assert shield.get_error_rate(*every_pattern_once) == 0.5
    assert shield.get_error_rate(np.ones((1, 4, 2)), np.ones((1, 4, 2))) == 0.5
