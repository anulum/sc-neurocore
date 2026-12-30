# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFormalSafetyGuard from former test_safety.py

"""Focused suite: TestFormalSafetyGuard from former test_safety.py."""

from __future__ import annotations

from sc_neurocore.evo_substrate.genome import (
    Genome,
)
from sc_neurocore.evo_substrate.safety import (
    FormalSafetyGuard,
    SafetyBounds,
)


class TestFormalSafetyGuard:
    """The formal safety guard on genomes."""

    def test_passes_valid(self) -> None:
        """A valid genome passes with no violation."""
        guard = FormalSafetyGuard()
        g = Genome()
        g.compute_id()
        result = guard.check(g)
        assert result.passed
        assert result.violations == []

    def test_rejects_invalid(self) -> None:
        """Too many neurons fail the guard and are counted."""
        guard = FormalSafetyGuard(SafetyBounds(max_neurons=10))
        g = Genome()  # 16 neurons > 10
        g.compute_id()
        result = guard.check(g)
        assert not result.passed
        assert not result.neuron_count_ok
        assert guard.rejected == 1

    def test_rejection_rate(self) -> None:
        """One rejection in two checks is a rate of 0.5."""
        guard = FormalSafetyGuard(SafetyBounds(max_neurons=10))
        g = Genome()
        g.compute_id()
        guard.check(g)  # fails
        g2 = Genome()
        g2.topology.num_neurons = 5
        g2.compute_id()
        guard.check(g2)  # passes
        assert guard.rejection_rate == 0.5

    def test_rejects_connectivity_and_bitstream_violations(self) -> None:
        """Connectivity and bitstream violations fail the guard."""
        guard = FormalSafetyGuard(SafetyBounds(max_connectivity=0.2, max_bitstream=64))
        g = Genome()
        g.topology.connectivity = 0.8
        g.topology.bitstream_length = 128
        g.compute_id()

        result = guard.check(g)

        assert not result.passed
        assert not result.connectivity_ok
        assert not result.bitstream_ok
        assert "connectivity=0.8>0.2" in result.violations
        assert "bitstream=128>64" in result.violations

    def test_check_agrees_with_size_limits_and_counts_each_candidate_once(self) -> None:
        """Both endpoints are valid and a single child can violate several limits."""
        bounds = SafetyBounds(
            min_neurons=8, max_neurons=24, max_layers=3, min_bitstream=64, max_bitstream=128
        )
        guard = FormalSafetyGuard(bounds)
        child = Genome()
        for size, layers, length in ((8, 1, 64), (24, 3, 128)):
            child.topology.num_neurons = size
            child.topology.num_layers = layers
            child.topology.bitstream_length = length
            assert bounds.is_within_bounds(child)
            assert guard.check(child).passed
        for size, layers, length, messages in (
            (7, 0, 63, ["neurons=7<8", "layers=0<1", "bitstream=63<64"]),
            (25, 4, 129, ["neurons=25>24", "layers=4>3", "bitstream=129>128"]),
        ):
            child.topology.num_neurons = size
            child.topology.num_layers = layers
            child.topology.bitstream_length = length
            assert not bounds.is_within_bounds(child)
            result = guard.check(child)
            assert not result.passed and result.connectivity_ok
            assert (
                not result.neuron_count_ok and not result.layer_count_ok and not result.bitstream_ok
            )
            assert result.violations == messages
        assert (guard.checked, guard.rejected) == (4, 2)
        assert guard.rejection_rate == 0.5
