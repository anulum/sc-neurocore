# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestDimensionality from former test_spike_train_stats_extended.py

"""Focused suite: TestDimensionality from former test_spike_train_stats_extended.py."""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.analysis.spike_stats import demixed_pca
from sc_neurocore.analysis.spike_stats import factor_analysis
from tests.spike_train_stats_extended_support import population as population


class TestDimensionality:
    """Demixed PCA and factor analysis of a five-train population."""

    def test_demixed_pca(self, population: list[np.ndarray[Any, Any]]) -> None:
        """Two conditions give two components over conditions and bins with their shares."""
        conds = {
            0: population[:3],
            1: population[2:],
        }
        proj, explained = demixed_pca(conds, n_components=2)
        assert proj.shape[:2] == (2, 2)
        assert explained.size == 2

    def test_factor_analysis(self, population: list[np.ndarray[Any, Any]]) -> None:
        """Two factors over five trains give 5x2 loadings and five noise variances."""
        loadings, psi = factor_analysis(population, n_factors=2)
        assert loadings.shape == (5, 2)
        assert psi.size == 5
