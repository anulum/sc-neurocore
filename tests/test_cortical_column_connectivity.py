# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestConnectivity from former test_cortical_column.py

"""Focused suite: TestConnectivity from former test_cortical_column.py."""

from __future__ import annotations

import pytest

from sc_neurocore.network.cortical_column import (
    CONN_PROBS,
    FULL_SIZES,
    K_BG,
    POPULATIONS,
    CorticalColumn,
)


class TestConnectivity:
    """Connectivity of the Potjans cortical microcircuit."""

    def test_populations_constant_matches_table5(self) -> None:
        """The populations match Potjans Table 5."""
        # Order is significant — many tests / docs rely on it.
        assert POPULATIONS == (
            "L23e",
            "L23i",
            "L4e",
            "L4i",
            "L5e",
            "L5i",
            "L6e",
            "L6i",
        )

    def test_conn_probs_shape_and_known_entries(self) -> None:
        """The connection probabilities are 8 by 8 with the published values."""
        assert CONN_PROBS.shape == (8, 8)
        # Spot-check a couple of entries from Potjans Table 5.
        # L23e ← L23e (recurrent superficial-pyramidal): 0.1009
        assert CONN_PROBS[0, 0] == pytest.approx(0.1009)
        # L5e ← L5i (deep-layer reciprocal inhibition): 0.3726
        assert CONN_PROBS[4, 5] == pytest.approx(0.3726)
        # L4i ← L23i: zero per Binzegger
        assert CONN_PROBS[3, 1] == pytest.approx(0.0029)

    def test_k_bg_table5(self) -> None:
        """The background in-degrees match Table 5."""
        # Background in-degree per cell from Potjans Table 5.
        assert K_BG["L23e"] == 1600
        assert K_BG["L6e"] == 2900  # Largest of the 8.

    def test_l4_to_l23e_weight_is_doubled(self) -> None:
        """The L4 to L2/3e weight is doubled."""
        # Per Potjans, the L4e → L2/3e edge is boosted to 2 · w_e.
        col = CorticalColumn(scale=0.02, scale_correction=False, delay_distribution=False, seed=42)
        assert col.w_l4_to_l23e == 2.0 * col.w_e

    def test_inhibitory_weight_uses_g_inh(self) -> None:
        """The inhibitory weight is -4 times the excitatory weight."""
        col = CorticalColumn(
            scale=0.02,
            scale_correction=False,
            g_inh=4.0,
            seed=42,
        )
        assert col.w_i == pytest.approx(-4.0 * col.w_e)

    @pytest.mark.parametrize("target", range(8), ids=POPULATIONS)
    def test_total_indegree_counts_every_connection_of_a_cell(self, target: int) -> None:
        """Every cell has its full-scale number of synapses, several of them from one cell."""
        col = CorticalColumn(scale=0.02, delay_distribution=False, seed=42)
        expected = sum(
            max(1, round(CONN_PROBS[target, source] * FULL_SIZES[name]))
            for source, name in enumerate(POPULATIONS)
            if CONN_PROBS[target, source] > 0.0
        )
        # The smallest populations have fewer cells than one cell has synapses from them.
        assert expected > col.n_total
        assert col.total_indegree(POPULATIONS[target]) == expected
