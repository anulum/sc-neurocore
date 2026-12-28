# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestQuantizeDelays from former test_compression_toolkit.py

"""Focused suite: TestQuantizeDelays from former test_compression_toolkit.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.compression import (
    quantize_delays,
)


class TestQuantizeDelays:
    """Quantising synaptic delays."""

    def test_basic(self) -> None:
        """Delays round to whole steps."""
        d = np.array([0.5, 1.7, 3.2, 5.0])
        q = quantize_delays(d, resolution=1)
        np.testing.assert_array_equal(q, np.array([0, 2, 3, 5]))

    def test_resolution_2(self) -> None:
        """A resolution of 2 gives even delays."""
        d = np.array([1.0, 2.5, 3.8, 7.0])
        q = quantize_delays(d, resolution=2)
        assert np.all(q % 2 == 0)

    def test_max_delay(self) -> None:
        """Delays are capped at the maximum."""
        d = np.array([1.0, 5.0, 10.0, 100.0])
        q = quantize_delays(d, resolution=1, max_delay=8)
        assert q.max() <= 8

    def test_negative_clamped(self) -> None:
        """Negative delays are clamped to 0."""
        d = np.array([-1.0, 0.0, 1.0])
        q = quantize_delays(d, resolution=1)
        assert q[0] == 0

    def test_dtype(self) -> None:
        """Quantised delays are int64."""
        d = np.array([1.5, 2.5])
        q = quantize_delays(d, resolution=1)
        assert q.dtype == np.int64

    @pytest.mark.parametrize("delay", [np.nan, np.inf, 1e19])
    def test_what_no_integer_holds_is_refused(self, delay: float) -> None:
        """It does not become a synapse without delay."""
        with pytest.raises(ValueError, match="numbers that 64-bit integers can hold"):
            quantize_delays(np.array([1.0, delay]))

    @pytest.mark.parametrize("resolution", [1, 2])
    def test_a_maximum_holds_for_every_number(self, resolution: int) -> None:
        """However long the delay is, it ends at the maximum."""
        q = quantize_delays(np.array([1e19, np.inf, 3.0]), resolution=resolution, max_delay=8)
        assert q.tolist() == [8, 8, 3 if resolution == 1 else 4]

    def test_the_largest_delay_of_a_coarse_grid_is_refused(self) -> None:
        """The step number fits into 64 bits, but the delay does not."""
        with pytest.raises(ValueError, match="numbers that 64-bit integers can hold"):
            quantize_delays(np.array([2.0**63]), resolution=4)
