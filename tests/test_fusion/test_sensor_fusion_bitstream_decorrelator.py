# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestBitstreamDecorrelator from former test_sensor_fusion.py

"""Focused suite: TestBitstreamDecorrelator from former test_sensor_fusion.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.fusion.sensor_fusion import (
    BitstreamDecorrelator,
)


class TestBitstreamDecorrelator:
    """Decorrelation and SCC measurement of fused bitstreams."""

    def test_decorrelate_produces_different_streams(self) -> None:
        """Two identical inputs come out as different streams."""
        dec = BitstreamDecorrelator(seed=42)
        a = np.ones((8, 64), dtype=np.uint8)
        b = np.ones((8, 64), dtype=np.uint8)
        result = dec.decorrelate([a, b])
        assert not np.array_equal(result[0], result[1])

    def test_decorrelate_preserves_shape(self) -> None:
        """Decorrelation keeps a stream's shape."""
        dec = BitstreamDecorrelator(seed=42)
        a = np.ones((16, 128), dtype=np.uint8)
        result = dec.decorrelate([a])
        assert result[0].shape == (16, 128)

    def test_sobol_method(self) -> None:
        """Sobol decorrelation keeps a stream's shape."""
        dec = BitstreamDecorrelator(seed=42)
        a = np.ones((4, 32), dtype=np.uint8)
        result = dec.decorrelate([a], method="sobol")
        assert result[0].shape == (4, 32)

    def test_scc_returns_bounded_value(self) -> None:
        """The SCC of two random streams lies between minus one and one."""
        dec = BitstreamDecorrelator(seed=42)
        rng = np.random.default_rng(0)
        a = rng.integers(0, 2, 100, dtype=np.uint8)
        b = rng.integers(0, 2, 100, dtype=np.uint8)
        scc = dec.measure_scc(a, b)
        assert -1.0 <= scc <= 1.0

    def test_scc_identical_streams(self) -> None:
        """A stream has an SCC of one with itself."""
        dec = BitstreamDecorrelator()
        a = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=np.uint8)
        scc = dec.measure_scc(a, a)
        assert abs(scc - 1.0) < 0.01

    def test_seed_zero_collides_and_resets_to_one(self) -> None:
        """A zero seed is replaced and decorrelation still keeps the shape."""
        # base_seed 0 makes the i=0 mask seed land on 0, which the generator
        # must bump to 1 (a zero LFSR seed produces a degenerate all-zero mask).
        dec = BitstreamDecorrelator(seed=0)
        stream = np.ones((2, 4), dtype=np.uint8)
        result = dec.decorrelate([stream])
        assert result[0].shape == (2, 4)

    def test_scc_of_silent_streams_is_zero(self) -> None:
        """Two all-zero streams have an SCC of zero."""
        dec = BitstreamDecorrelator()
        zeros = np.zeros(8, dtype=np.float64)
        assert dec.measure_scc(zeros, zeros) == 0.0

    def test_scc_refuses_what_is_no_bitstream(self) -> None:
        """Values other than 0 and 1, empty streams and unequal lengths have no SCC."""
        dec = BitstreamDecorrelator()
        with pytest.raises(ValueError, match="bits_a"):
            dec.measure_scc(np.array([1.5, 0.5]), np.array([1.0, 0.0]))
        with pytest.raises(ValueError, match="bits_a"):
            dec.measure_scc(np.zeros(0), np.zeros(0))
        with pytest.raises(ValueError, match="equal length"):
            dec.measure_scc(np.zeros((2, 4)), np.zeros(4))

    def test_scc_keeps_the_correlation_of_rare_events(self) -> None:
        """One event in each stream of a million bits, at different places, gives minus one."""
        first, second = np.zeros((2, 8, 160_000), dtype=np.uint8)
        first[0, 0] = second[7, 5] = 1
        dec = BitstreamDecorrelator()
        assert dec.measure_scc(first, second) == -1.0
        assert dec.measure_scc(first, first) == 1.0
