# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Repetition code: what it corrects and what it refuses

"""The repetition code corrects a minority of flipped copies and refuses what it cannot do."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from sc_neurocore.quantum.qec import QecShield


@pytest.mark.parametrize("distance", [1, 3, 5])
def test_every_minority_of_flipped_copies_is_corrected(distance: int) -> None:
    """All patterns of up to (distance - 1) / 2 flips decode to the original bits."""
    shield = QecShield(distance=distance)
    bits = np.array([[0, 1, 1, 0], [1, 0, 1, 1]], dtype=np.uint8)
    for count in range((distance - 1) // 2 + 1):
        for flipped in combinations(range(distance), count):
            copies = shield.encode(bits)
            assert copies.shape == (2, distance, 4)
            copies[:, list(flipped)] ^= 1
            np.testing.assert_array_equal(shield.decode(copies), bits)


def test_a_syndrome_marks_the_neighbours_of_a_flipped_copy() -> None:
    """A flip of the middle copy differs from both neighbours, in that bit only."""
    shield = QecShield()
    copies = shield.encode(np.array([[1, 0, 1]], dtype=np.uint8))
    assert shield.get_error_rate(shield.extract_syndromes(copies)) == 0.0
    copies[0, 1, 2] ^= 1
    syndromes = shield.extract_syndromes(copies)
    np.testing.assert_array_equal(syndromes, [[[0, 0, 1], [0, 0, 1]]])
    assert shield.get_error_rate(syndromes) == pytest.approx(2.0 / 6.0)


@pytest.mark.parametrize("code", ["surface", "Repetition", ""])
def test_an_unknown_code_is_refused(code: str) -> None:
    """A shield of an unknown code would return its input unprotected."""
    with pytest.raises(ValueError, match=f"no code '{code}', only 'repetition'"):
        QecShield(code_type=code)


@pytest.mark.parametrize("distance", [-1, 0, 2, 4])
def test_a_distance_without_a_majority_is_refused(distance: int) -> None:
    """An even number of copies can be tied, and no copy holds nothing."""
    with pytest.raises(ValueError, match=f"positive odd number, not {distance}"):
        QecShield(distance=distance)
