# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the decoders for Poisson spike counts

"""The Bayesian and the maximum likelihood decoder against the Poisson distribution of SciPy."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import poisson

from sc_neurocore.analysis.spike_stats.decoding import bayesian_decode, maximum_likelihood_decode


def test_the_tuning_table_holds_counts_and_not_rates() -> None:
    """One spike in 0.1 s fits 15 Hz better than 5 Hz, but 5 spikes better than 15."""
    rates, window_s = np.array([[5.0], [15.0]]), 0.1
    assert poisson.pmf(1, 1.5) > poisson.pmf(1, 0.5)
    assert maximum_likelihood_decode(np.array([1]), rates * window_s) == 1
    assert maximum_likelihood_decode(np.array([1]), rates) == 0


def test_the_decoders_maximise_the_poisson_probabilities() -> None:
    """Both choose the stimulus with the largest product of probabilities, with and without prior."""
    rng = np.random.default_rng(11)
    for _ in range(100):
        means = rng.uniform(0.2, 6.0, size=(5, 4))
        counts = rng.poisson(means[rng.integers(5)])
        prior = rng.dirichlet(np.ones(5))
        likelihood = np.prod(poisson.pmf(counts, means), axis=1)
        assert maximum_likelihood_decode(counts, means) == np.argmax(likelihood)
        assert bayesian_decode(counts, means) == np.argmax(likelihood)
        assert bayesian_decode(counts, means, prior) == np.argmax(prior * likelihood)


def test_the_prior_decides_between_equal_tunings() -> None:
    """The more probable of two stimuli with the same tuning wins, the first one without prior."""
    counts, means = np.array([2, 3]), np.array([[2.0, 3.0], [2.0, 3.0]])
    assert bayesian_decode(counts, means, np.array([0.4, 0.6])) == 1
    assert bayesian_decode(counts, means) == 0


def test_a_spike_of_a_silent_neuron_speaks_against_the_stimulus() -> None:
    """An expected count of zero stays finite and loses once the neuron fires."""
    means = np.array([[0.0, 5.0], [1.0, 1.0]])
    assert maximum_likelihood_decode(np.array([1, 5]), means) == 1
    assert maximum_likelihood_decode(np.array([0, 5]), means) == 0


def test_a_table_without_stimuli_is_refused() -> None:
    """There is no index to return for a table without rows."""
    with pytest.raises(ValueError, match="at least one stimulus"):
        maximum_likelihood_decode(np.array([1, 1]), np.empty((0, 2)))


def test_counts_and_prior_must_match_the_table() -> None:
    """A single count for two neurons or a prior for three of two stimuli is refused."""
    means = np.ones((2, 2))
    with pytest.raises(ValueError, match="needs 2 counts and 2 prior"):
        bayesian_decode(np.array([1]), means)
    with pytest.raises(ValueError, match=r"got shapes \(2,\) and \(3,\)"):
        bayesian_decode(np.array([1, 1]), means, np.ones(3) / 3)
    with pytest.raises(ValueError, match="needs 2 counts"):
        maximum_likelihood_decode(np.array([1, 1, 1]), means)
