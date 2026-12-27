# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the distances between spike trains against known values

"""Distances between spike trains against values worked out by hand and a plain loop over time.

The trains ``FIRST`` and ``SECOND`` with their intervals are the example that the authors of PySpike
work out on paper in its tests; the value of the other pair there comes from their program SPIKY.
"""

from __future__ import annotations

from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import (
    adaptive_spike_distance,
    hunter_milton_similarity,
    isi_distance,
    isi_profile,
    schreiber_similarity,
    spike_distance,
    spike_distance_matrix,
    spike_profile,
    spike_sync,
    spike_sync_profile,
    van_rossum_distance,
)
from sc_neurocore.analysis.spike_stats import distance as distance_module

FIRST = [0.2, 0.4, 0.6, 0.7]
SECOND = [0.3, 0.45, 0.8, 0.9, 0.95]


def _binary(times: list[float], steps: int = 1001) -> np.ndarray[Any, Any]:
    """Return a train with steps of 1 ms that has a spike at each of the times (s)."""
    train = np.zeros(steps)
    train[np.round(np.array(times) * 1000).astype(int)] = 1.0
    return train


def _around(spikes: list[float], t: float, end: float) -> tuple[float, int | None, int | None]:
    """Return the interval of a train around a time, and its spikes before and after it."""
    before = max((i for i, s in enumerate(spikes) if s <= t), default=None)
    after = min((i for i, s in enumerate(spikes) if s > t), default=None)
    if before is None:
        return max(spikes[0], spikes[1] - spikes[0]), None, 0
    if after is None:
        return max(end - spikes[-1], spikes[-1] - spikes[-2]), before, None
    return spikes[after] - spikes[before], before, after


def _slow_spike_distance(
    a: list[float], b: list[float], end: float, threshold: float = 0.0, points: int = 20_000
) -> float:
    """Average the definition of the SPIKE-distance over a fine grid of times."""
    total = 0.0
    for k in range(points):
        t = (k + 0.5) * end / points
        parts = []
        for own, other in ((a, b), (b, a)):
            interval, before, after = _around(own, t, end)
            seen = [min(0.0, 2 * other[0] - other[1]), *other]
            seen.append(max(end, 2 * other[-1] - other[-2]))
            gaps = [
                min(abs(own[i] - s) for s in seen) if i is not None else None
                for i in (before, after)
            ]
            if before is None or after is None:
                weighed = next(gap for gap in gaps if gap is not None)
            else:
                assert gaps[0] is not None and gaps[1] is not None
                weighed = (gaps[0] * (own[after] - t) + gaps[1] * (t - own[before])) / interval
            parts.append((interval, weighed))
        (x, first), (y, second) = parts
        mean = (x + y) / 2
        total += (first * y + second * x) / (2 * mean * max(mean, threshold))
    return total / points


def _random_trains() -> tuple[list[float], list[float]]:
    """Draw two trains over 2 s."""
    rng = np.random.default_rng(8)
    return sorted(rng.uniform(0, 2, 9).tolist()), sorted(rng.uniform(0, 2, 14).tolist())


def test_isi_distance_compares_the_intervals_of_the_same_time() -> None:
    """The mean over time of the ten pieces of the example, and a pair with 1/3 by hand."""
    cuts = [0.0, 0.2, 0.3, 0.4, 0.45, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]
    ratios = [0.1 / 0.3, 0.1 / 0.3, 0.05 / 0.2, 0.05 / 0.2, 0.15 / 0.35]
    ratios += [0.25 / 0.35, 0.05 / 0.35, 0.2 / 0.3, 0.25 / 0.3, 0.25 / 0.3]
    wanted = sum(r * (v - u) for r, (u, v) in zip(ratios, pairwise(cuts), strict=True))
    assert isi_distance(_binary(FIRST), _binary(SECOND)) == pytest.approx(wanted)
    a, b = _binary([0.0, 0.01, 0.04], 41), _binary([0.0, 0.03, 0.04], 41)
    assert isi_distance(a, b) == pytest.approx(1 / 3)
    assert isi_distance(a, a) == 0.0


def test_silent_trains_have_one_interval_over_the_recording() -> None:
    """Two silent trains are equal; a spike in the middle halves the interval."""
    silent = np.zeros(41)
    assert isi_distance(silent, silent) == 0.0
    assert isi_distance(silent, _binary([0.02], 41)) == pytest.approx(0.5)
    assert spike_distance(np.array([]), np.array([])) == 0.0


def test_spike_distance_has_the_value_of_spiky() -> None:
    """Both orders of the trains and of their spikes give the published value."""
    a, b = np.array([0.0, 2.0, 5.0, 8.0]), np.array([9.0, 0.0, 1.0, 5.0])
    assert spike_distance(a, b, 0.0, 10.0) == pytest.approx(0.186309523809523814, abs=1e-14)
    assert spike_distance(b, a, 0.0, 10.0) == pytest.approx(0.186309523809523814, abs=1e-14)
    assert spike_distance(a, a, 0.0, 10.0) == 0.0


def test_spike_distance_follows_its_definition() -> None:
    """Random trains agree with the definition averaged over a fine grid."""
    a, b = _random_trains()
    fast = spike_distance(np.array(a), np.array(b), 0.0, 2.0)
    assert fast == pytest.approx(_slow_spike_distance(a, b, 2.0), abs=1e-4)


def test_the_threshold_makes_shifts_inside_a_burst_count_less() -> None:
    """The adaptive distance follows its definition, with the threshold given or not."""
    a, b = _random_trains()
    trains = np.array(a), np.array(b)
    given = adaptive_spike_distance(*trains, 0.0, 2.0, threshold=0.25)
    assert given == pytest.approx(_slow_spike_distance(a, b, 2.0, 0.25), abs=1e-4)
    plain = spike_distance(*trains, 0.0, 2.0)
    assert adaptive_spike_distance(*trains, 0.0, 2.0, threshold=0.0) == pytest.approx(plain)
    pool = [
        length
        for spikes in (a, b)
        for length in (
            max(spikes[0], spikes[1] - spikes[0]),
            *np.diff(spikes),
            max(2.0 - spikes[-1], spikes[-1] - spikes[-2]),
        )
    ]
    threshold = float(np.sqrt(np.mean(np.square(pool))))
    automatic = adaptive_spike_distance(*trains, 0.0, 2.0)
    assert automatic == pytest.approx(
        adaptive_spike_distance(*trains, 0.0, 2.0, threshold=threshold)
    )
    assert given < plain and automatic < plain


def test_the_bins_of_a_profile_average_to_the_distance() -> None:
    """Profiles see the whole trains, so a cut between two spikes changes nothing."""
    a, b = np.array(FIRST), np.array(SECOND)
    profile = spike_profile(a, b, n_bins=7)
    assert profile.shape == (7,)
    assert profile.mean() == pytest.approx(spike_distance(a, b))
    assert profile.max() <= 1.0
    trains = _binary(FIRST), _binary(SECOND)
    ratios = isi_profile(*trains, n_bins=10)
    assert ratios.mean() == pytest.approx(isi_distance(*trains))
    np.testing.assert_allclose(ratios[:4], [1 / 3, 1 / 3, 1 / 3, 0.25])
    regular = np.zeros(1001)
    regular[::20] = 1.0
    np.testing.assert_array_equal(isi_profile(regular, regular), np.zeros(50))


def test_spike_sync_counts_the_spikes_with_a_partner() -> None:
    """Two spikes coincide within half of the shortest interval next to them."""
    a, b = np.array([0.1, 0.5]), np.array([0.8, 0.11])
    assert spike_sync(a, b) == 0.5
    assert spike_sync(np.array([1.0]), np.array([4.0]), 0.0, 10.0) == 1.0
    assert spike_sync(np.array([1.0]), np.array([7.0]), 0.0, 10.0) == 0.0
    assert spike_sync(np.array([]), a) == 0.0
    assert spike_sync(np.array([]), np.array([])) == 1.0


def test_a_pair_of_spikes_across_the_edge_of_a_bin_still_coincides() -> None:
    """Each bin holds the share of its own spikes; a bin without a spike has none."""
    profile = spike_sync_profile(np.array([0.499, 0.8]), np.array([0.501]), n_bins=4)
    np.testing.assert_array_equal(profile, [np.nan, 1.0, 1.0, 0.0])


@pytest.mark.parametrize("step", [0, 150, 299])
def test_van_rossum_distance_of_one_spike_more(step: int) -> None:
    """It is the root of 1/2 wherever the spike is, also in the last step."""
    train = np.zeros(300)
    train[step] = 1.0
    assert van_rossum_distance(train, np.zeros(300)) == pytest.approx(np.sqrt(0.5))


def test_van_rossum_distance_of_a_shift() -> None:
    """Spikes 5 ms apart give ``1 - exp(-5/10)`` for the square at 10 ms."""
    a, b = _binary([0.1], 300), _binary([0.105], 300)
    assert van_rossum_distance(a, b) ** 2 == pytest.approx(1 - np.exp(-0.5))
    assert van_rossum_distance(np.array([]), a) == 0.0
    assert np.isnan(van_rossum_distance(a, b, tau_ms=0.0))


def test_schreiber_similarity_of_two_gaussians() -> None:
    """Gaussians a distance d apart overlap by ``exp(-d**2 / (4 sigma**2))``; never below 0."""
    a = _binary([0.1], 400)
    near = schreiber_similarity(a, _binary([0.106], 400), sigma_ms=5.0)
    assert near == pytest.approx(np.exp(-36 / 100), abs=1e-3)
    far = schreiber_similarity(a, _binary([0.3], 400), sigma_ms=5.0)
    assert far == pytest.approx(0.0, abs=1e-12)
    assert schreiber_similarity(a, np.zeros(400)) == 0.0


def test_hunter_milton_averages_each_train_and_then_both() -> None:
    """The two spikes of the first train count together as much as the one of the second."""
    got = hunter_milton_similarity(np.array([0.2, 0.095]), np.array([0.1]))
    near, far = np.exp(-0.5), np.exp(-10.0)
    assert got == pytest.approx(((near + far) / 2 + near) / 2)
    assert hunter_milton_similarity(np.array([]), np.array([0.1])) == 0.0


def test_the_matrix_holds_the_distance_that_was_asked_for() -> None:
    """Every pair has its distance; an unknown name is refused and not replaced."""
    trains = [np.array(FIRST), np.array(SECOND), np.array([0.5])]
    matrix = spike_distance_matrix(trains)
    np.testing.assert_array_equal(matrix, matrix.T)
    np.testing.assert_array_equal(np.diag(matrix), np.zeros(3))
    assert matrix[0, 1] == spike_distance(trains[0], trains[1])
    sync = spike_distance_matrix(trains, "spike_sync")
    assert sync[1, 2] == 1.0 - spike_sync(trains[1], trains[2])
    edits = spike_distance_matrix([np.array([0.1]), np.array([0.1, 0.4])], "victor_purpura")
    assert edits[0, 1] == 1.0
    with pytest.raises(ValueError, match="metric must be one of"):
        spike_distance_matrix(trains, "isi_distance")


def test_unusable_input_is_refused() -> None:
    """A recording needs a length, a time has to be finite and a profile needs a bin."""
    a = np.array([0.1])
    for measure in (spike_distance, spike_sync, adaptive_spike_distance):
        with pytest.raises(ValueError, match="t_end must be later"):
            measure(a, a, 1.0, 1.0)
        with pytest.raises(ValueError, match="must be finite"):
            measure(a, np.array([np.nan]))
    with pytest.raises(ValueError, match="must be finite"):
        hunter_milton_similarity(a, np.array([np.inf]))
    with pytest.raises(ValueError, match="t_end must be later"):
        isi_distance(np.ones(1), np.ones(1))
    with pytest.raises(ValueError, match="n_bins"):
        spike_profile(a, a, n_bins=0)


@pytest.mark.skipif(
    not (distance_module._HAS_RUST and distance_module._ssc is not None),
    reason="the Rust spike_stats_core helper is not built in this checkout",
)
def test_the_rust_helper_gives_the_same_distances() -> None:
    """Where the helper is built, it agrees with the bins of the Python profiles."""
    a, b = (np.array(train) for train in _random_trains())
    assert spike_distance(a, b, 0.0, 2.0) == pytest.approx(
        spike_profile(a, b, 1, 0.0, 2.0)[0], rel=1e-12
    )
    assert spike_sync(a, b, 0.0, 2.0) == spike_sync_profile(a, b, 1, 0.0, 2.0)[0]
