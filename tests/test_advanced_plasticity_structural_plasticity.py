# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestStructuralPlasticity from former test_advanced_plasticity.py

"""Focused suite: TestStructuralPlasticity from former test_advanced_plasticity.py."""

from __future__ import annotations

from typing import Any, cast

from sc_neurocore.network.projection import Projection
from sc_neurocore.network.population import Population
from sc_neurocore.network.network import Network
import numpy as np
import pytest
from sc_neurocore.learning.advanced import (
    StructuralPlasticity,
)


class TestStructuralPlasticity:
    """Pruning and growing synapses."""

    def test_prune(self, simple_net: tuple[Network, Population, Population, Projection]) -> None:
        """Pruning zeroes some weights."""
        _, _, _, proj = simple_net
        proj.data[:] = 0.001
        sp = StructuralPlasticity(prune_threshold=0.05)
        sp.update(proj)
        assert np.sum(proj.data == 0.0) > 0

    def test_grow(self, simple_net: tuple[Network, Population, Population, Projection]) -> None:
        """Growing adds positive weights."""
        _, _, _, proj = simple_net
        proj.data[:] = 0.0
        sp = StructuralPlasticity(growth_rate=1.0, prune_threshold=0.001)
        sp.update(proj)
        assert np.any(proj.data > 0)

    def test_zero_growth_rate_grows_nothing_and_strong_weights_stay_intact(
        self, simple_net: tuple[Network, Population, Population, Projection]
    ) -> None:
        """growth_rate=0 never regrows pruned synapses, and strong weights are untouched."""
        _, _, _, proj = simple_net
        proj.data[:] = 0.001
        sp_zero = StructuralPlasticity(growth_rate=0.0, prune_threshold=0.05)
        sp_zero.update(proj)
        assert np.all(proj.data == 0.0)

        proj.data[:] = 0.5
        sp_keep = StructuralPlasticity(growth_rate=0.5, prune_threshold=0.05)
        sp_keep.update(proj)
        assert np.all(proj.data == 0.5)

    def test_seeded_rng_is_reproducible_and_invalid_params_fail(
        self, simple_net: tuple[Network, Population, Population, Projection]
    ) -> None:
        """Explicit rng reproduces identical regrowth and invalid parameters fail closed."""
        _, _, _, proj = simple_net
        proj.data[:] = 0.0
        sp_a = StructuralPlasticity(growth_rate=0.5, prune_threshold=0.01, rng=42)
        sp_a.update(proj)
        first = proj.data.copy()

        proj.data[:] = 0.0
        sp_b = StructuralPlasticity(
            growth_rate=0.5,
            prune_threshold=0.01,
            rng=np.random.default_rng(42),
        )
        sp_b.update(proj)
        np.testing.assert_array_equal(first, proj.data)

        with pytest.raises(ValueError, match="growth_rate"):
            StructuralPlasticity(growth_rate=-0.1)
        with pytest.raises(ValueError, match="growth_rate"):
            StructuralPlasticity(growth_rate=1.5)
        with pytest.raises(ValueError, match="prune_threshold"):
            StructuralPlasticity(prune_threshold=-0.01)
        with pytest.raises(TypeError, match="rng must be"):
            StructuralPlasticity(rng=cast(Any, True))
