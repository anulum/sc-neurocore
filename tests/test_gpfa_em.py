# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — End of the EM iterations of GPFA

"""When the EM iterations of GPFA end, and that they repeat."""

from __future__ import annotations

from typing import Any

import numpy as np

from sc_neurocore.analysis.spike_stats.gpfa import gpfa, gpfa_em, gpfa_pca_init

Array = np.ndarray[Any, Any]


def _fit(max_iter: int, tol: float) -> tuple[Array, Array, Array, Array, list[float]]:
    """Fit two latents to the counts of six neurons that rise and fall together."""
    drive = np.sin(np.arange(40) / 4.0)
    rates = 3.0 + np.outer(np.linspace(-1.5, 2.0, 6), drive)
    y = np.random.default_rng(1).poisson(rates).astype(np.float64)
    c0, d0, r0, tau = gpfa_pca_init(y, 2, 1.0)
    return gpfa_em(y, c0, d0, r0, tau, max_iter, tol)


def test_the_iterations_end_at_the_tolerance() -> None:
    """Only the last change of the log-likelihood is smaller than the tolerance."""
    changes = np.abs(np.diff(_fit(2000, 1e-2)[4]))
    assert changes.size < 1999
    assert changes[-1] < 1e-2
    assert (changes[:-1] >= 1e-2).all()


def test_the_iterations_end_at_the_largest_number() -> None:
    """A tolerance of zero leaves the number of iterations to ``max_iter``."""
    assert len(_fit(3, 0.0)[4]) == 3


def test_a_second_run_repeats_the_first() -> None:
    """Nothing is random, so both runs give the same bits."""
    first, second = _fit(20, 1e-4), _fit(20, 1e-4)
    assert first[4] == second[4]
    for one, other in zip(first[:4], second[:4], strict=True):
        np.testing.assert_array_equal(one, other)


def test_a_fit_of_trains_iterates_from_the_components_of_their_counts() -> None:
    """``gpfa`` bins the trains, starts from the components and counts timescales in bins."""
    steps = np.random.default_rng(6).random((6, 25, 20)) < 0.1
    counts = steps.sum(axis=2).astype(np.float64)
    c0, d0, r0, tau = gpfa_pca_init(counts, 2, 20.0)
    trajectories, c, d, r, likelihoods = gpfa_em(counts, c0, d0, r0, tau / 20.0, 20, 1e-4)
    trains = list(steps.reshape(6, 500).astype(np.int32))
    fit = gpfa(trains, n_latents=2, bin_ms=20.0, max_iter=20, tol=1e-4, backend="python")
    assert fit["log_likelihoods"] == likelihoods
    for name, expected in (("trajectories", trajectories), ("C", c), ("d", d), ("R", r)):
        np.testing.assert_array_equal(fit[name], expected)
