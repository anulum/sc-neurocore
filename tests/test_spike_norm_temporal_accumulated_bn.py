# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTemporalAccumulatedBN from former test_spike_norm.py

"""Test the normalisation with the inputs of all steps so far (Jiang et al., 2024)."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.spike_norm import TemporalAccumulatedBN


def drifting_steps(number: int) -> list[np.ndarray[tuple[int, ...], np.dtype[np.float64]]]:
    """Give batches of 32 samples and 3 features whose mean rises by one with each step."""
    rng = np.random.default_rng(7)
    return [rng.normal(step, 1.0, size=(32, 3)) for step in range(number)]


def test_a_step_is_normalised_with_all_inputs_up_to_it() -> None:
    """The mean and the variance are those of the steps so far, put behind one another."""
    steps = drifting_steps(5)
    layer = TemporalAccumulatedBN(n_features=3)
    for number, batch in enumerate(steps):
        seen = np.concatenate(steps[: number + 1])
        expected = (batch - seen.mean(axis=0)) / np.sqrt(seen.var(axis=0) + 1e-5)
        np.testing.assert_allclose(layer.forward(batch), expected, rtol=1e-10, atol=1e-12)


def test_a_steady_input_stays_normalised() -> None:
    """After 200 steps of one distribution the output has a mean near 0 and a spread near 1."""
    rng = np.random.default_rng(8)
    layer = TemporalAccumulatedBN(n_features=2)
    for _ in range(200):
        output = layer.forward(rng.normal(3.0, 2.0, size=(64, 2)))
    assert abs(output.mean()) < 0.3
    assert output.std() == pytest.approx(1.0, abs=0.2)


def test_every_step_keeps_running_values_of_its_own() -> None:
    """After a training each step is normalised with what the inputs up to it looked like."""
    layer = TemporalAccumulatedBN(n_features=3, T=3)
    for _ in range(150):
        layer.reset()
        for batch in drifting_steps(3):
            layer.forward(batch)
    seen = drifting_steps(3)
    layer.reset()
    for number, batch in enumerate(seen):
        so_far = np.concatenate(seen[: number + 1])
        expected = (batch - so_far.mean(axis=0)) / np.sqrt(so_far.var(axis=0) + 1e-5)
        np.testing.assert_allclose(layer.forward(batch, training=False), expected, atol=1e-5)


def test_the_running_values_move_by_the_momentum() -> None:
    """One batch moves the values of its step a quarter of the way and leaves the others."""
    layer = TemporalAccumulatedBN(n_features=1, momentum=0.25, T=2)
    layer.forward(np.array([[2.0], [6.0]]))
    assert (layer.running_means[0][0], layer.running_vars[0][0]) == (1.0, 1.75)
    assert (layer.running_means[1][0], layer.running_vars[1][0]) == (0.0, 1.0)


def test_the_scales_and_shifts_belong_to_the_steps() -> None:
    """The factor of a step is squared, and a step after the last uses the values of the last."""
    layer = TemporalAccumulatedBN(n_features=1, eps=0.0, T=2)
    layer.scales[:] = [1.0, 2.0]
    layer.gammas[1][:] = 3.0
    layer.betas[1][:] = 0.5
    outputs = [layer.forward(np.array([1.0]), training=False)[0] for _ in range(3)]
    assert outputs == [1.0, 14.0, 14.0]


def test_a_reset_begins_a_new_sample() -> None:
    """The same steps give the same outputs after a reset, and others without one."""
    steps = drifting_steps(3)
    layer = TemporalAccumulatedBN(n_features=3)
    before = [layer.forward(batch) for batch in steps]
    layer.reset()
    np.testing.assert_array_equal([layer.forward(batch) for batch in steps], before)
    assert not np.allclose([layer.forward(batch) for batch in steps], before)
