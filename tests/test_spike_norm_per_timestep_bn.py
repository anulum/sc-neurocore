# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPerTimestepBN from former test_spike_norm.py

"""Test the normalisation with values of its own for every step (Kim and Panda, 2021)."""

from __future__ import annotations

import numpy as np

from sc_neurocore.spike_norm import PerTimestepBN


def test_a_batch_is_normalised_with_its_own_mean_and_variance() -> None:
    """In training the scale and the shift of the step act on the normalised batch."""
    batch = np.random.default_rng(1).normal(4.0, 3.0, size=(64, 2))
    layer = PerTimestepBN(n_features=2, T=3)
    layer.gammas[1][:] = 2.0
    layer.betas[1][:] = -1.0
    expected = 2.0 * (batch - batch.mean(axis=0)) / np.sqrt(batch.var(axis=0) + 1e-5) - 1.0
    np.testing.assert_allclose(layer.forward(batch, t=1), expected, rtol=1e-12)


def test_after_the_training_every_step_uses_its_own_values() -> None:
    """Steps with the means 0, 5 and 10 are each brought back to a mean of zero."""
    rng = np.random.default_rng(2)
    layer = PerTimestepBN(n_features=2, T=3)
    for _ in range(150):
        for step in range(3):
            layer.forward(rng.normal(5.0 * step, 1.0, size=(64, 2)), t=step)
    for step in range(3):
        output = layer.forward(np.full((1, 2), 5.0 * step), t=step, training=False)
        np.testing.assert_allclose(output, 0.0, atol=0.2)


def test_a_step_after_the_last_uses_the_values_of_the_last() -> None:
    """Step 9 of a layer with two steps is step 1."""
    layer = PerTimestepBN(n_features=1, T=2)
    layer.betas[1][:] = 7.0
    assert layer.forward(np.zeros((1, 1)), t=9, training=False)[0, 0] == 7.0
