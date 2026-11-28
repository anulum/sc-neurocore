# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — test_sobol_dimensions.py

"""Multi-dimensional Sobol values against an independent Joe-Kuo implementation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from scipy.stats import qmc

from sc_neurocore.edge.sobol import SobolGenerator


@pytest.mark.parametrize("dimension", range(1, 17))
def test_complete_dimension_matches_joe_kuo(dimension: int) -> None:
    """Every 16-bit coordinate matches the independent digital-net oracle."""
    oracle = qmc.Sobol(d=16, scramble=False, bits=16).random_base2(16)
    expected = (oracle[:, dimension - 1] * 65536).astype(np.uint16) ^ np.uint16(0x8000)
    generator = SobolGenerator(seed=0, dimension=dimension)
    actual = np.array([generator.step() for _ in range(65536)], dtype=np.uint16)
    np.testing.assert_array_equal(actual, expected)
    assert len(set(int(value) for value in actual)) == 65536
    previous = int(actual[-1])
    assert generator.step() == previous
    assert generator.step() == previous ^ 0x8000


@pytest.mark.parametrize("dimension", [True, False, 0, -1, 17, 1.0, "2", None])
def test_invalid_dimension_is_refused(dimension: Any) -> None:
    """Only integral, non-boolean dimensions in the documented range are accepted."""
    with pytest.raises(ValueError, match="dimension"):
        SobolGenerator(dimension=dimension)


@pytest.mark.parametrize("dimension", [1, 2, 3, 16])
def test_dimension_reset_and_packed_encoding(dimension: int) -> None:
    """Reset retains the coordinate and packed output retains bit ordering."""
    generator = SobolGenerator(seed=123, dimension=dimension)
    expected = [generator.step() < 23456 for _ in range(131)]
    generator.reset(seed=123)
    packed = generator.encode(23456, 131)
    assert [bool(int(packed[i // 64]) & (1 << (i % 64))) for i in range(131)] == expected
    generator.reset(seed=123)
    assert not generator.encode(0, 5).any()
    assert generator.encode(65535, 0).size == 0
