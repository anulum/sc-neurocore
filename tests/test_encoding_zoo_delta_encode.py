# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDeltaEncode from former test_encoding_zoo.py

"""Delta coding: a spike for each change from one step to the next that is large enough."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.encoding import delta_encode


class TestDeltaEncode:
    """Delta encoding of changes."""

    def test_1d(self) -> None:
        """Only the two jumps of a 1-D signal fire."""
        spikes = delta_encode(np.array([0.0, 0.0, 0.5, 0.5, 1.0]), threshold=0.3)
        np.testing.assert_array_equal(spikes, [[0], [0], [1], [0], [1]])

    def test_2d(self) -> None:
        """Each column of a 2-D signal is encoded by itself."""
        signal = np.random.default_rng(0).random((20, 4))
        spikes = delta_encode(signal, threshold=0.1)
        assert spikes.shape == (20, 4)
        for channel in range(4):
            alone = delta_encode(signal[:, channel], threshold=0.1)
            np.testing.assert_array_equal(spikes[:, channel], alone[:, 0])


@pytest.mark.parametrize("dtype", ["float64", "int8", "uint8", "int64", "uint64"])
def test_the_sign_tells_a_rise_from_a_fall(dtype: str) -> None:
    """A signed spike is 1 for a rise and -1 for a fall, for every type of number."""
    signal = np.array([10, 90, 90, 5, 6], dtype=dtype)
    spikes = delta_encode(signal, threshold=2, signed=True)
    np.testing.assert_array_equal(spikes[:, 0], [0, 1, 0, -1, 0])
    np.testing.assert_array_equal(delta_encode(signal, threshold=2), np.abs(spikes))
