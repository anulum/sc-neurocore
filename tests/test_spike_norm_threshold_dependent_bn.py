# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestThresholdDependentBN from former test_spike_norm.py

"""Test the normalisation to the size of the threshold (Zheng et al., 2021)."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.spike_norm import ThresholdDependentBN


@pytest.mark.parametrize("threshold", [0.5, 1.0, 5.0])
def test_the_spread_of_the_output_is_the_threshold(threshold: float) -> None:
    """Whatever the input, the output has a mean of zero and the threshold as its deviation."""
    batch = np.random.default_rng(1).normal(4.0, 3.0, size=(256, 3))
    output = ThresholdDependentBN(n_features=3, threshold=threshold).forward(batch)
    np.testing.assert_allclose(output.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(output.std(axis=0), threshold, rtol=1e-5)


def test_the_running_values_serve_after_the_training() -> None:
    """One batch moves them a quarter of the way; one sample is then normalised with them."""
    layer = ThresholdDependentBN(n_features=1, threshold=2.0, momentum=0.25, eps=0.0)
    layer.forward(np.array([[2.0], [6.0]]))
    assert (layer.running_mean[0], layer.running_var[0]) == (1.0, 1.75)
    layer.gamma[:] = 3.0
    layer.beta[:] = 0.5
    output = layer.forward(np.array([[2.0]]), training=False)
    np.testing.assert_allclose(output, 3.0 * 2.0 / np.sqrt(1.75) + 0.5, rtol=1e-12)
