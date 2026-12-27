# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDeepSNNStack from former test_residual.py

"""Test stacks of residual blocks: what reaches the last block of a deep one."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.residual import DeepSNNStack, MembraneShortcutBlock


def test_a_stack_without_learned_weights_passes_its_input_on() -> None:
    """The shortcuts of 50 membrane blocks form one way that no neuron stands in."""
    stack = DeepSNNStack(n_features=8, n_blocks=50, block_type="ms")
    for block in stack.blocks:
        assert isinstance(block, MembraneShortcutBlock)
        block.W2[:] = 0.0
    signal = np.random.default_rng(1).normal(size=8)
    np.testing.assert_array_equal(stack.forward(signal), signal)


def test_a_deep_membrane_stack_answers_to_its_input() -> None:
    """With its defaults the last of 50 blocks tells two inputs apart, step by step."""
    rng = np.random.default_rng(2)
    first, second = (rng.random((2, 16)) < 0.5).astype(float)
    stack = DeepSNNStack(n_features=16, n_blocks=50)
    answer = stack.forward(first)
    assert np.all(np.isfinite(answer))
    assert not np.array_equal(answer, first)
    stack.reset()
    assert not np.allclose(stack.forward(second), answer)


def test_every_block_has_weights_of_its_own() -> None:
    """Two blocks of a stack are not copies of one another."""
    first, second = DeepSNNStack(n_features=4, n_blocks=2).blocks
    assert isinstance(first, MembraneShortcutBlock) and isinstance(second, MembraneShortcutBlock)
    assert not np.array_equal(first.W1, second.W1)


def test_a_spike_stack_keeps_every_spike() -> None:
    """The output of a `sew` stack is a spike train that holds the spikes of the input."""
    spikes = (np.random.default_rng(3).random(16) < 0.5).astype(float)
    output = DeepSNNStack(n_features=16, n_blocks=5, block_type="sew").forward(spikes)
    assert set(np.unique(output)) <= {0.0, 1.0}
    assert np.all(output[spikes == 1] == 1)


@pytest.mark.parametrize(("block_type", "depth"), [("ms", 6), ("sew", 3)])
def test_the_depth_counts_the_weight_matrices(block_type: str, depth: int) -> None:
    """A membrane block has two weight matrices, a spike-element-wise block one."""
    stack = DeepSNNStack(n_features=4, n_blocks=3, block_type=block_type)
    assert (stack.n_blocks, stack.depth) == (3, depth)


@pytest.mark.parametrize("block_type", ["ms", "sew"])
def test_a_reset_reaches_every_block(block_type: str) -> None:
    """The same steps give the same outputs again after a reset."""
    steps = np.random.default_rng(4).random((5, 8))
    stack = DeepSNNStack(n_features=8, n_blocks=4, block_type=block_type)
    before = [stack.forward(step) for step in steps]
    stack.reset()
    np.testing.assert_array_equal([stack.forward(step) for step in steps], before)


def test_an_unknown_kind_of_block_is_refused() -> None:
    """A misspelt kind does not give a stack of another kind."""
    with pytest.raises(ValueError, match="block_type must be 'ms' or 'sew', got 'MS'"):
        DeepSNNStack(n_features=4, block_type="MS")
