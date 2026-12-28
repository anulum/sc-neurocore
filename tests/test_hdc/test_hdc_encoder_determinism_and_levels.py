# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — HDC encoder determinism, tie policies, level encoding

"""Seeded determinism, bundle tie policies, item memory, and level encoding."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
import pytest

from sc_neurocore.hdc import HDCEncoder


def test_seeded_encoders_reproduce_the_same_draws() -> None:
    """Two encoders with one seed draw the same vectors."""
    first = HDCEncoder(dim=256, seed=7)
    second = HDCEncoder(dim=256, seed=7)
    for _ in range(3):
        assert np.array_equal(first.generate_random_vector(), second.generate_random_vector())


def test_different_seeds_draw_different_vectors() -> None:
    """Another seed draws another vector."""
    first = HDCEncoder(dim=256, seed=7)
    second = HDCEncoder(dim=256, seed=8)
    assert not np.array_equal(first.generate_random_vector(), second.generate_random_vector())


def test_item_memory_is_cached_and_name_distinct() -> None:
    """A name keeps its vector, also when the caller changes the copy."""
    enc = HDCEncoder(dim=256, seed=3)
    country = enc.item("country")
    assert np.array_equal(country, enc.item("country"))
    assert not np.array_equal(country, enc.item("capital"))
    country[0] ^= 1
    assert not np.array_equal(country, enc.item("country"))


def test_bundle_tie_policy_zeros_matches_historical_strict_majority() -> None:
    """A tie gives 0 when nothing else is asked for."""
    enc = HDCEncoder(dim=4)
    v1 = np.array([1, 0, 1, 0], dtype=np.uint8)
    v2 = np.array([1, 1, 0, 0], dtype=np.uint8)
    assert np.array_equal(enc.bundle([v1, v2]), np.array([1, 0, 0, 0], dtype=np.uint8))


def test_bundle_tie_policy_ones_sets_tied_positions() -> None:
    """A tie gives 1 when that is asked for."""
    enc = HDCEncoder(dim=4, tie_policy="ones")
    v1 = np.array([1, 0, 1, 0], dtype=np.uint8)
    v2 = np.array([1, 1, 0, 0], dtype=np.uint8)
    assert np.array_equal(enc.bundle([v1, v2]), np.array([1, 1, 1, 0], dtype=np.uint8))


def test_bundle_tie_policy_random_is_seeded_and_majority_elsewhere() -> None:
    """Only the tied places take the seeded draw."""
    enc = HDCEncoder(dim=4, seed=11, tie_policy="random")
    reference = HDCEncoder(dim=4, seed=11)
    tie_break = reference.generate_random_vector()
    v1 = np.array([1, 0, 1, 0], dtype=np.uint8)
    v2 = np.array([1, 1, 0, 0], dtype=np.uint8)
    bundled = enc.bundle([v1, v2])
    assert bundled[0] == 1 and bundled[3] == 0
    assert bundled[1] == tie_break[1] and bundled[2] == tie_break[2]


def test_bundle_odd_count_never_consults_the_tie_policy() -> None:
    """Three vectors have no tie."""
    enc = HDCEncoder(dim=4, seed=11, tie_policy="random")
    v1 = np.array([1, 0, 1, 0], dtype=np.uint8)
    v2 = np.array([1, 1, 0, 0], dtype=np.uint8)
    v3 = np.array([1, 1, 0, 0], dtype=np.uint8)
    assert np.array_equal(enc.bundle([v1, v2, v3]), np.array([1, 1, 0, 0], dtype=np.uint8))


def test_bundle_without_ties_skips_the_tie_break_draw() -> None:
    """The generator is left where it was when no place is tied."""
    enc = HDCEncoder(dim=2, seed=5, tie_policy="random")
    v1 = np.array([1, 0], dtype=np.uint8)
    v2 = np.array([1, 0], dtype=np.uint8)
    assert np.array_equal(enc.bundle([v1, v2]), np.array([1, 0], dtype=np.uint8))
    reference = HDCEncoder(dim=2, seed=5)
    assert np.array_equal(enc.generate_random_vector(), reference.generate_random_vector())


def test_level_encoding_distances_grow_linearly() -> None:
    """Each level lies one equal step further from the first."""
    enc = HDCEncoder(dim=1024, seed=2)
    family = enc.level_vectors(0.0, 1.0, 9)
    per_gap = (1024 // 2) // 8
    base = family[0]
    for level in range(9):
        distance = int(np.count_nonzero(np.bitwise_xor(base, family[level])))
        assert distance == level * per_gap


def test_level_encoding_is_cached_and_clips_out_of_range_values() -> None:
    """A value outside the range takes the level at its end."""
    enc = HDCEncoder(dim=512, seed=4)
    family = enc.level_vectors(-1.0, 1.0, 5)
    assert np.array_equal(enc.encode_level(-5.0, -1.0, 1.0, levels=5), family[0])
    assert np.array_equal(enc.encode_level(5.0, -1.0, 1.0, levels=5), family[4])
    assert np.array_equal(enc.encode_level(0.0, -1.0, 1.0, levels=5), family[2])
    assert np.array_equal(family, enc.level_vectors(-1.0, 1.0, 5))


@pytest.mark.parametrize("levels", (1, 0, -3))
def test_level_encoding_rejects_fewer_than_two_levels(levels: int) -> None:
    """One level tells nothing apart."""
    enc = HDCEncoder(dim=64, seed=1)
    with pytest.raises(ValueError, match="levels"):
        enc.level_vectors(0.0, 1.0, levels)


def test_level_encoding_rejects_non_integer_levels() -> None:
    """A number of levels is an integer."""
    enc = HDCEncoder(dim=64, seed=1)
    with pytest.raises(ValueError, match="levels"):
        enc.level_vectors(0.0, 1.0, cast(int, 4.0))


@pytest.mark.parametrize(("low", "high"), ((1.0, 0.0), (0.0, 0.0), (math.nan, 1.0)))
def test_level_encoding_rejects_invalid_ranges(low: float, high: float) -> None:
    """The lower end lies below the upper one and both are numbers."""
    enc = HDCEncoder(dim=64, seed=1)
    with pytest.raises(ValueError, match="low and high"):
        enc.level_vectors(low, high, 4)


def test_encode_level_rejects_non_finite_values() -> None:
    """A value that is NaN has no level."""
    enc = HDCEncoder(dim=64, seed=1)
    with pytest.raises(ValueError, match="value"):
        enc.encode_level(math.nan, 0.0, 1.0)


@pytest.mark.parametrize("dim", (0, -5))
def test_encoder_rejects_non_positive_dimension(dim: int) -> None:
    """A vector has at least one place."""
    with pytest.raises(ValueError, match="dim"):
        HDCEncoder(dim=dim)


def test_encoder_rejects_non_integer_dimension() -> None:
    """A number of places is an integer."""
    with pytest.raises(ValueError, match="dim"):
        HDCEncoder(dim=cast(int, 64.0))


def test_encoder_rejects_unknown_tie_policy() -> None:
    """Only the listed policies for a tie are taken."""
    with pytest.raises(ValueError, match="tie_policy"):
        HDCEncoder(dim=64, tie_policy="coin")


def test_majority_rejects_non_positive_count() -> None:
    """A majority needs at least one vector."""
    enc = HDCEncoder(dim=4)
    with pytest.raises(ValueError, match="count"):
        enc.majority(np.zeros(4, dtype=np.int64), 0)


def test_majority_takes_whole_counts_only() -> None:
    """Half a one more would have been cut off, and the bit with it."""
    enc = HDCEncoder(dim=2)
    assert enc.majority(np.array([2, 1], dtype=np.uint8), 3).tolist() == [1, 0]
    with pytest.raises(ValueError, match="whole counts of ones"):
        enc.majority(np.array([1.9, 1.0]), 3)
