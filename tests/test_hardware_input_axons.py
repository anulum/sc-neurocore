# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the input axons that a mapping needs

"""Count the sources that reach a core and hold them against what the device has."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from sc_neurocore.hardware import Deployer, DeviceFamily, Mapper, NeuronPlacement, get_device
from sc_neurocore.hardware import input_axons

#: Neurons 0, 1 and 2 reach neuron 3, and neuron 0 reaches neuron 2 too.
NETWORK = np.zeros((4, 4))
NETWORK[[0, 1, 2], 3] = (0.5, -0.25, 1.0)
NETWORK[0, 2] = 0.5
TWO_A_CORE = [NeuronPlacement(i, i // 2, i % 2) for i in range(4)]


def test_a_source_needs_one_axon_on_each_core_it_reaches() -> None:
    """Neuron 0 has two targets on the second core and counts once; nothing reaches the first."""
    assert input_axons(NETWORK, TWO_A_CORE) == {0: 0, 1: 3}


def test_a_neuron_without_a_place_is_no_target() -> None:
    """Only neuron 2 is placed, and only neuron 0 reaches it."""
    assert input_axons(NETWORK, TWO_A_CORE[2:3]) == {1: 1}
    assert input_axons(NETWORK, []) == {}


@pytest.mark.parametrize(("axons", "fits"), [(3, True), (2, False)])
def test_a_core_with_too_few_axons_does_not_hold_the_mapping(axons: int, fits: bool) -> None:
    """The same network, cores and slots fit or not by the number of axons alone."""
    device = replace(
        get_device(DeviceFamily.FPGA_GENERIC), cores=2, neurons_per_core=2, axons_per_core=axons
    )
    deployer = Deployer()
    package = deployer.package(NETWORK, device, Mapper().map_greedy(NETWORK, device))
    assert package.metadata["max_axons_used"] == 3
    assert package.metadata["fits"] is fits
    assert deployer.validate(package) is fits
    assert f"Axons used:  3 / {axons}" in deployer.summary(package)


def test_the_weights_decide_which_sources_reach_a_core() -> None:
    """A connection whose weight is zero needs no axon."""
    device = replace(get_device(DeviceFamily.FPGA_GENERIC), neurons_per_core=2)
    weights = NETWORK.copy()
    weights[1, 3] = 0.0
    package = Deployer().package(NETWORK, device, TWO_A_CORE, weights=weights)
    assert package.metadata["max_axons_used"] == 2
