# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the likelihood of a long series

"""Compare the likelihood of a long series of observations between the backends."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.world_model.predictive_model import KalmanFilter, LinearGaussianSSM
from tests.test_world_model.kalman_filter_hosts import require_kernel

STEPS = 4000


@pytest.mark.parametrize("backend", ["rust", "julia", "go", "mojo"])
def test_the_likelihood_does_not_drift_from_python(backend: str) -> None:
    """The likelihood adds logarithms at every step, so an inexact one grows with the series."""
    require_kernel(backend)
    model = LinearGaussianSSM.random(3, 2, seed=17)
    observations = np.random.default_rng(17).normal(size=(STEPS, 2))
    reference = KalmanFilter(model).filter(observations, backend="python").log_likelihood
    likelihood = KalmanFilter(model).filter(observations, backend=backend).log_likelihood
    assert abs(likelihood - reference) <= 1e-12 * abs(reference)
