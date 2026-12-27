# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMembranePotentialBN from former test_spike_norm.py

"""Test the normalisation of the potential and its move into the threshold (Guo et al., 2023)."""

from __future__ import annotations

import numpy as np

from sc_neurocore.spike_norm import MembranePotentialBN


def test_a_batch_of_potentials_is_normalised_in_training() -> None:
    """Each neuron gets a mean of zero and a deviation of one, then its scale and shift."""
    batch = np.random.default_rng(1).normal(4.0, 3.0, size=(256, 2))
    layer = MembranePotentialBN(n_features=2)
    layer.gamma[:] = 2.0
    layer.beta[:] = 1.0
    output = layer.forward(batch)
    np.testing.assert_allclose(output.mean(axis=0), 1.0, rtol=1e-12)
    np.testing.assert_allclose(output.std(axis=0), 2.0, rtol=1e-5)


def test_the_thresholds_give_the_same_spikes_as_the_normalisation() -> None:
    """After the training a comparison with the moved threshold decides like the normalised one."""
    rng = np.random.default_rng(2)
    layer = MembranePotentialBN(n_features=4, threshold=1.0)
    for _ in range(100):
        layer.forward(rng.normal(3.0, 2.0, size=(64, 4)))
    layer.gamma[:] = [0.5, 1.0, 1.5, 2.0]
    layer.beta[:] = [0.0, 0.2, 0.0, -0.2]
    potential = rng.normal(3.0, 2.0, size=(500, 4))
    spread = np.sqrt(layer.running_var + layer.eps)
    normalised = layer.gamma * (potential - layer.running_mean) / spread + layer.beta
    spikes = layer.forward(potential, training=False) >= layer.fused_threshold()
    np.testing.assert_array_equal(spikes, normalised >= 1.0)
    assert 0 < spikes.sum() < spikes.size


def test_a_single_sample_is_its_own_mean() -> None:
    """The potentials of one sample come out as the shift, and their mean moves towards them."""
    layer = MembranePotentialBN(n_features=2, momentum=0.5)
    layer.beta[:] = 0.25
    np.testing.assert_array_equal(layer.forward(np.array([4.0, 8.0])), [0.25, 0.25])
    np.testing.assert_array_equal(layer.running_mean, [2.0, 4.0])
