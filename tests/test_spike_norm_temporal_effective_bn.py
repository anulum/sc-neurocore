# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTemporalEffectiveBN from former test_spike_norm.py

"""Test the normalisation with one factor for each step (Duan et al., 2022)."""

from __future__ import annotations

import numpy as np

from sc_neurocore.spike_norm import TemporalEffectiveBN


def test_the_factor_of_the_step_weights_the_normalised_batch() -> None:
    """The factor acts on the scaled and shifted batch, and a late step uses the last factor."""
    batch = np.random.default_rng(1).normal(4.0, 3.0, size=(64, 2))
    layer = TemporalEffectiveBN(n_features=2, T=2)
    layer.gamma[:] = 2.0
    layer.beta[:] = 1.0
    layer.lambdas[:] = [0.5, 3.0]
    normalised = (batch - batch.mean(axis=0)) / np.sqrt(batch.var(axis=0) + 1e-5)
    np.testing.assert_allclose(layer.forward(batch, t=0), 0.5 * (2 * normalised + 1), rtol=1e-12)
    np.testing.assert_allclose(layer.forward(batch, t=8), 3.0 * (2 * normalised + 1), rtol=1e-12)


def test_after_the_training_all_steps_share_their_values() -> None:
    """Steps with the means 0 and 2 keep their distance around the common mean of 1."""
    rng = np.random.default_rng(2)
    layer = TemporalEffectiveBN(n_features=1, T=2)
    for _ in range(300):
        for step in range(2):
            layer.forward(rng.normal(2.0 * step, 1.0, size=(256, 1)), t=step)
    first, second = (
        layer.forward(np.full((1, 1), 2.0 * step), t=step, training=False)[0, 0]
        for step in range(2)
    )
    np.testing.assert_allclose([first, second], [-1.0, 1.0], atol=0.2)
