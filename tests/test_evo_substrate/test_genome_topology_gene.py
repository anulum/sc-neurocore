# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTopologyGene from former test_genome.py

"""Focused suite: TestTopologyGene from former test_genome.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.evo_substrate.genome import (
    TopologyGene,
)


class TestTopologyGene:
    """The topology gene of a genome."""

    def test_from_vector_clamps(self) -> None:
        """Decoded sizes and connectivity are clamped to their floors."""
        v = np.array([0.0, 0.0, -1.0, -1.0, 0.0])
        tg = TopologyGene.from_vector(v)
        assert tg.num_neurons >= 2
        assert tg.num_layers >= 1
        assert tg.connectivity >= 0.01
        assert tg.bitstream_length >= 32

    def test_large_counts_cannot_wrap_into_an_admissible_topology(self) -> None:
        """Clamping precedes integer conversion even if a mutation overflowed."""
        high = TopologyGene.from_vector(np.array([1e100, np.inf, 0.5, 0.25, 2.0**31]))
        assert (high.num_neurons, high.num_layers, high.bitstream_length) == (2**31 - 1,) * 3
        low = TopologyGene.from_vector(np.array([-np.inf, -1e100, 0.5, 0.25, -np.inf]))
        assert (low.num_neurons, low.num_layers, low.bitstream_length) == (2, 1, 32)
        within = TopologyGene.from_vector(np.array([3.9, 2.5, 0.5, 0.25, 47.8]))
        assert (within.num_neurons, within.num_layers, within.bitstream_length) == (3, 2, 47)
