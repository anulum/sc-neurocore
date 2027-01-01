# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestShufflingDecorrelator from former test_utils_extended.py

"""Focused suite: TestShufflingDecorrelator from former test_utils_extended.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.utils.decorrelators import (
    ShufflingDecorrelator,
)


class TestShufflingDecorrelator:
    """Decorrelating bitstreams by shuffling."""

    def test_preserves_bit_count(self) -> None:
        """Shuffling must keep exact same number of ones."""
        bs = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0], dtype=np.uint8)
        dec = ShufflingDecorrelator(window_size=8, seed=42)
        result = dec.process(bs)
        assert result.sum() == bs.sum()
        assert len(result) == len(bs)

    def test_preserves_probability(self) -> None:
        """On a long bitstream, probability should be unchanged."""
        rng = np.random.default_rng(7)
        bs = (rng.random(1024) < 0.3).astype(np.uint8)
        dec = ShufflingDecorrelator(window_size=16, seed=99)
        result = dec.process(bs)
        assert result.mean() == pytest.approx(bs.mean(), abs=1e-12)

    @pytest.mark.parametrize("length", [0, 5, 100])
    def test_a_short_last_window_keeps_its_ones(self, length: int) -> None:
        """A length that the window does not divide loses no bit."""
        bs = np.ones(length, dtype=np.uint8)
        result = ShufflingDecorrelator(window_size=16, seed=1).process(bs)
        np.testing.assert_array_equal(result, bs)
        assert result.dtype == bs.dtype

    def test_bits_stay_in_their_window(self) -> None:
        """Every window, the short last one too, keeps its own number of ones."""
        bs = (np.random.default_rng(3).random(37) < 0.4).astype(np.uint8)
        before = bs.copy()
        result = ShufflingDecorrelator(window_size=8, seed=5).process(bs)
        starts = np.arange(0, 37, 8)
        np.testing.assert_array_equal(
            np.add.reduceat(result, starts), np.add.reduceat(before, starts)
        )
        np.testing.assert_array_equal(bs, before)

    def test_changes_bit_positions(self) -> None:
        """Shuffled output should differ from input in at least some positions."""
        rng = np.random.default_rng(0)
        bs = (rng.random(256) < 0.5).astype(np.uint8)
        dec = ShufflingDecorrelator(window_size=16, seed=42)
        result = dec.process(bs)
        # With p=0.5 and window=16, very unlikely to be identical
        assert not np.array_equal(result, bs)
