# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMembraneShortcutBlock from former test_residual.py

"""Test the residual block whose shortcut passes every neuron (Hu et al., 2024)."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.residual import MembraneShortcutBlock


def one_neuron(threshold: float = 1.0) -> MembraneShortcutBlock:
    """Give a block of width 1 that answers with 0.5 to a spike of its first neuron."""
    block = MembraneShortcutBlock(n_features=1, threshold=threshold)
    block.W1[:] = threshold
    block.W2[:] = 0.5
    return block


def test_the_input_is_added_behind_the_neurons() -> None:
    """An input that fires no neuron comes out unchanged, one that does with the weights on top."""
    block = MembraneShortcutBlock(n_features=2)
    block.W1[:] = np.eye(2)
    block.W2[:] = [[0.25, 0.0], [-0.5, 0.0]]
    np.testing.assert_array_equal(block.forward(np.array([0.0, 0.75])), [0.0, 0.75])
    np.testing.assert_array_equal(block.forward(np.array([2.0, -3.0])), [2.25, -3.5])


def test_a_neuron_adds_up_its_input_and_leaks() -> None:
    """An input of 0.3 reaches 0.3, 0.571, 0.817 and 1.039, so the fourth step fires."""
    block = one_neuron()
    outputs = [float(block.forward(np.array([0.3]))[0]) for _ in range(5)]
    assert outputs == [0.3, 0.3, 0.3, 0.8, 0.3]


def test_a_neuron_starts_again_at_zero_after_a_spike() -> None:
    """What lies above the threshold is not carried into the next step."""
    block = one_neuron()
    assert block.forward(np.array([1.5]))[0] == 2.0
    assert block.forward(np.array([0.75]))[0] == 0.75


@pytest.mark.parametrize("threshold", [0.5, 1.0])
def test_a_spike_of_the_input_fires_a_neuron_at_once(threshold: float) -> None:
    """Zeros and ones as input reach the thresholds that are in use."""
    assert one_neuron(threshold).forward(np.ones(1))[0] == 1.5


def test_a_reset_forgets_the_steps_before() -> None:
    """The same steps give the same outputs again after a reset, and others without one."""
    rng = np.random.default_rng(5)
    steps = rng.random((6, 16))
    block = MembraneShortcutBlock(n_features=16)
    before = [block.forward(step) for step in steps]
    block.reset()
    np.testing.assert_array_equal([block.forward(step) for step in steps], before)
    assert not np.array_equal([block.forward(step) for step in steps], before)
