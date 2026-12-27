# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSEWBlock from former test_residual.py

"""Test the spike-element-wise residual block (Fang et al., 2021)."""

from __future__ import annotations

import numpy as np

from sc_neurocore.residual import SEWBlock


def test_an_output_is_the_spike_or_the_input() -> None:
    """Of four neurons one fires and has an input, one only fires, one only has an input."""
    block = SEWBlock(n_features=4)
    block.W[:] = [[1.0, 0.0, 0, 0], [1.0, 0.0, 0, 0], [0.0, 0.5, 0, 0], [0.0, 0.0, 0, 0]]
    np.testing.assert_array_equal(block.forward(np.array([1.0, 0, 1.0, 0])), [1, 1, 1, 0])


def test_a_neuron_adds_up_and_loses_the_threshold() -> None:
    """A drive of 0.75 fires in the steps 2, 3 and 4 and leaves nothing after them."""
    block = SEWBlock(n_features=2)
    block.W[:] = [[0.0, 0.0], [0.75, 0.0]]
    outputs = [int(block.forward(np.array([1.0, 0.0]))[1]) for _ in range(8)]
    assert outputs == [0, 1, 1, 1, 0, 1, 1, 1]


def test_a_reset_forgets_the_steps_before() -> None:
    """After a reset the neuron needs two steps again."""
    block = SEWBlock(n_features=2)
    block.W[:] = [[0.0, 0.0], [0.75, 0.0]]
    drive = np.array([1.0, 0.0])
    assert block.forward(drive)[1] == 0
    block.reset()
    assert [int(block.forward(drive)[1]) for _ in range(2)] == [0, 1]
