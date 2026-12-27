# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestComplexityPdfEdge from former test_variability_edge_cases.py

"""The density of the inter-spike intervals against values by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import complexity_pdf


def test_the_density_of_three_equally_frequent_intervals() -> None:
    """Of 10, 20 and 30 ms in two bins of 10 ms the first holds one, the second two.

    The densities are 1 / 3 and 2 / 3 over 0.01 s. The interval of 20 ms lies on the edge between
    the bins, and all of its cases go into the second one.
    """
    intervals = np.tile([10, 20, 30], 40)
    train = np.zeros(intervals.sum() + 1)
    train[np.append(0, np.cumsum(intervals))] = 1.0
    np.testing.assert_allclose(complexity_pdf(train, bins=2), [100 / 3, 200 / 3])
    np.testing.assert_allclose(complexity_pdf(train, dt=0.01, bins=2), [10 / 3, 20 / 3])


@pytest.mark.parametrize("period", [5, 1000])
def test_a_train_without_different_intervals_has_no_density(period: int) -> None:
    """A regular and a nearly silent train give no bins."""
    train = np.zeros(2000)
    train[::period] = 1.0
    assert complexity_pdf(train).size == 0


def test_a_density_needs_a_length_of_time() -> None:
    """Steps without a length are refused."""
    with pytest.raises(ValueError, match="dt must be positive"):
        complexity_pdf(np.ones(10), dt=0.0)
