# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the estimate of undetected spikes

"""The estimate of undetected spikes against normal amplitudes with a known part cut away."""

from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import amplitude_cutoff


@pytest.mark.parametrize("missing", [0.0, 0.05, 0.1, 0.2, 0.3])
def test_known_part_missing(missing: float) -> None:
    """Quantiles of the normal distribution without the lowest ones give the part left out."""
    n = 20_000
    kept = range(int(missing * n), n)
    amplitudes = np.array([NormalDist().inv_cdf((i + 0.5) / n) for i in kept])
    # The smoothing blurs the edge by three bins, where the density is 0.4 at most.
    tolerance = 3.0 * np.ptp(amplitudes) / 500.0 * 0.4
    assert amplitude_cutoff(amplitudes, bins=500) == pytest.approx(missing, abs=tolerance)


@pytest.mark.parametrize("n", [1000, 10_000])
def test_nothing_missing_from_a_sample(n: int) -> None:
    """Complete normal amplitudes give about 0, although their histogram is never symmetric."""
    rng = np.random.default_rng(4)
    estimates = [amplitude_cutoff(rng.normal(10.0, 1.0, n)) for _ in range(50)]
    # The upper tail beyond the height of the lowest bin holds a few spikes of a sample.
    assert np.mean(estimates) < 10.0 / n


def test_half_or_more_missing() -> None:
    """Amplitudes that are most frequent at the lower edge give 1/2."""
    amplitudes = np.array([NormalDist().inv_cdf(q) for q in np.linspace(0.7, 0.9999, 5000)])
    assert amplitude_cutoff(amplitudes) == 0.5


def test_too_few() -> None:
    """Fewer than ten amplitudes give NaN."""
    assert np.isnan(amplitude_cutoff(np.arange(9.0)))
