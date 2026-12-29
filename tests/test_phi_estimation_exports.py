# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Phi estimators as exports of the analysis package

"""The Phi estimators as exports of the analysis package."""

from __future__ import annotations

import numpy as np

import sc_neurocore.analysis as analysis
from sc_neurocore.analysis.phi_estimation import phi_star
from tests.phi_estimation_support import _correlated


def test_phi_estimators_are_public_analysis_exports() -> None:
    """The analysis package exposes the maintained Phi estimator surface."""
    data = _correlated(n_channels=3, seed=31)

    assert analysis.phi_star(data, tau=1, backend="python") == phi_star(
        data,
        tau=1,
        backend="python",
    )
    assert analysis.phi_from_spike_trains(np.zeros((3, 30), dtype=np.uint8)) == 0.0
    assert "phi_star" in analysis.__all__
    assert "phi_from_spike_trains" in analysis.__all__
