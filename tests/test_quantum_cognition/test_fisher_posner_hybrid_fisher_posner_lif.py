# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHybridFisherPosnerLIF from former test_fisher_posner.py

"""Focused suite: TestHybridFisherPosnerLIF from former test_fisher_posner.py."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from sc_neurocore.quantum_cognition.fisher_posner import (
    HybridFisherPosnerLIF,
)
from sc_neurocore.quantum_cognition.spin_pool import (
    SpinPoolMPS,
)
from sc_neurocore.refusals import AuthoredRefusal

PoolAndNeuron = tuple[SpinPoolMPS, HybridFisherPosnerLIF]


@pytest.fixture
def pool_and_neuron() -> PoolAndNeuron:
    """Return an eight-site spin pool and the neuron coupled to its first site."""
    pool = SpinPoolMPS(n_sites=8)
    neuron = HybridFisherPosnerLIF(neuron_id=0, spin_pool=pool)
    return pool, neuron


class TestHybridFisherPosnerLIF:
    """Membrane, ATP and spin-pool coupling of the hybrid Fisher-Posner LIF neuron."""

    def test_resting_state(self, pool_and_neuron: PoolAndNeuron) -> None:
        """A new neuron rests at -70 mV with full ATP and no spike."""
        _, neuron = pool_and_neuron
        assert neuron.Vm == -70.0
        assert neuron.atp_level == 1.0
        assert not neuron.is_spiking

    def test_subthreshold_no_spike(self, pool_and_neuron: PoolAndNeuron) -> None:
        """Small input should not trigger a spike."""
        _, neuron = pool_and_neuron
        vm, spiked = neuron.step(5.0)
        assert not spiked
        assert vm > -70.0  # slight depolarisation

    def test_suprathreshold_spike(self, pool_and_neuron: PoolAndNeuron) -> None:
        """Large input should trigger a spike."""
        _, neuron = pool_and_neuron
        assert any(neuron.step(100.0)[1] for _ in range(50))
        assert neuron.get_state()["total_spikes"] == 1

    def test_metabolic_failure(self, pool_and_neuron: PoolAndNeuron) -> None:
        """Depleted ATP should prevent spiking (metabolic failure)."""
        _, neuron = pool_and_neuron
        neuron.atp_level = 0.0
        neuron.Vm = -45.0  # above threshold
        _, spiked = neuron.step(100.0)
        assert not spiked
        assert neuron.get_state()["metabolic_failures"] == 1

    def test_atp_regeneration(self, pool_and_neuron: PoolAndNeuron) -> None:
        """ATP should regenerate over time via quantum efficiency."""
        _, neuron = pool_and_neuron
        neuron.atp_level = 0.5
        for _ in range(100):
            neuron.step(0.0)
        assert neuron.atp_level > 0.5

    def test_spike_feeds_back_to_pool(self, pool_and_neuron: PoolAndNeuron) -> None:
        """Spiking should call apply_measurement on the spin pool."""
        pool, neuron = pool_and_neuron
        initial_count = pool.get_status()["measurement_count"]
        assert any(neuron.step(100.0)[1] for _ in range(100))
        assert pool.get_status()["measurement_count"] == initial_count + 1

    def test_v_property(self, pool_and_neuron: PoolAndNeuron) -> None:
        """The v property aliases Vm in both directions."""
        _, neuron = pool_and_neuron
        neuron.Vm = -55.0
        assert neuron.v == -55.0
        neuron.v = -60.0
        assert neuron.Vm == -60.0

    def test_reset(self, pool_and_neuron: PoolAndNeuron) -> None:
        """Resetting restores the resting potential, full ATP and a zero spike count."""
        _, neuron = pool_and_neuron
        neuron.step(100.0)
        neuron.reset_state()
        assert neuron.Vm == -70.0
        assert neuron.atp_level == 1.0
        assert neuron.get_state()["total_spikes"] == 0

    def test_get_state(self, pool_and_neuron: PoolAndNeuron) -> None:
        """The state snapshot names the neuron and reports its membrane and ATP."""
        _, neuron = pool_and_neuron
        state = neuron.get_state()
        assert "neuron_id" in state
        assert "Vm" in state
        assert "atp_level" in state

    def test_neuron_requires_a_pair_before_its_first_step(self) -> None:
        """A valid site on its own cannot supply the singlet probability."""
        pool = SpinPoolMPS(n_sites=1)
        with pytest.raises(AuthoredRefusal, match="at least two spin sites"):
            HybridFisherPosnerLIF(neuron_id=0, spin_pool=pool)

    @pytest.mark.parametrize("site", [0, 1])
    def test_spike_projects_a_prepared_pair(self, site: int) -> None:
        """Measuring either spin leaves half the singlet probability at the other site."""
        pool = SpinPoolMPS(n_sites=2, seed=42)
        pool.set_statevector(np.array([0, 1, -1, 0], dtype=np.complex128) / np.sqrt(2))
        neuron = HybridFisherPosnerLIF(site, pool)
        assert pool.get_local_atp_efficiency(1 - site) == pytest.approx(1.0)
        assert neuron.step(500.0) == (-70.0, True)
        assert pool.get_status()["measurement_count"] == 1
        assert pool.get_local_atp_efficiency(1 - site) == pytest.approx(0.5)

    def test_invalid_neuron_id(self) -> None:
        """A neuron index outside the spin pool is refused."""
        pool = SpinPoolMPS(n_sites=4)
        with pytest.raises(ValueError):
            HybridFisherPosnerLIF(neuron_id=5, spin_pool=pool)

    def test_invalid_type(self) -> None:
        """A spin pool of the wrong type is refused."""
        with pytest.raises(TypeError):
            HybridFisherPosnerLIF(neuron_id=0, spin_pool=cast(SpinPoolMPS, "not a pool"))
