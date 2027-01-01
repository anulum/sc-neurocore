# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestStochasticQuantize from former test_federated_sc.py

"""Focused suite: TestStochasticQuantize from former test_federated_sc.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.federated.federated_sc import (
    stochastic_quantize,
)


class TestStochasticQuantize:
    """Unbiased stochastic quantisation."""

    def test_unbiased(self) -> None:
        """The mean of many quantisations is within 0.05 of the gradient."""
        g = np.array([0.3, 0.7, 0.5])
        results = [
            stochastic_quantize(g, levels=4, rng=np.random.default_rng(i)) for i in range(1000)
        ]
        mean_q = np.mean(results, axis=0)
        for i in range(3):
            assert abs(mean_q[i] - g[i]) < 0.05

    def test_output_in_range(self) -> None:
        """Quantised values stay within the gradient range."""
        rng = np.random.default_rng(42)
        g = np.array([-1.0, 0.5, 2.0])
        q = stochastic_quantize(g, levels=8, rng=rng)
        assert q.min() >= g.min() - 0.01
        assert q.max() <= g.max() + 0.01

    @pytest.mark.parametrize("levels", [1, 0, -3])
    def test_a_range_needs_two_levels(self, levels: int) -> None:
        """One level gave a gradient that is not a number."""
        with pytest.raises(ValueError, match="levels must be at least 2"):
            stochastic_quantize(np.array([0.1, 0.9]), levels, np.random.default_rng(1))

    def test_constant_gradient(self) -> None:
        """A constant gradient quantises to itself."""
        rng = np.random.default_rng(42)
        g = np.array([0.5, 0.5, 0.5])
        q = stochastic_quantize(g, levels=4, rng=rng)
        np.testing.assert_array_almost_equal(q, g)
