# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the covariance of spike counts

"""The sample covariance of spike counts, worked out by hand for one, two and three trains."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import covariance_matrix, spike_count_covariance


def _train(counts: list[int], bin_size: int = 5) -> np.ndarray[Any, Any]:
    """Return a train with the given number of spikes in each bin."""
    return np.concatenate([np.arange(bin_size) < count for count in counts]).astype(np.uint8)


def test_one_train_has_the_variance_it_has_beside_others() -> None:
    """Counts 1 and 3 have the sample variance 2, alone and in a pair."""
    train = _train([1, 3])
    assert covariance_matrix([train], bin_size=5).tolist() == [[2.0]]
    assert covariance_matrix([train, train], bin_size=5).tolist() == [[2.0, 2.0], [2.0, 2.0]]


def test_the_covariances_by_hand() -> None:
    """Counts [1, 3, 2], [2, 0, 1] and [0, 1, 5] deviate by [-1, 1, 0], [1, -1, 0], [-2, -1, 3]."""
    trains = [_train([1, 3, 2]), _train([2, 0, 1]), _train([0, 1, 5])]
    wanted = np.array([[2.0, -2.0, 1.0], [-2.0, 2.0, -1.0], [1.0, -1.0, 14.0]]) / 2
    assert covariance_matrix(trains, bin_size=5) == pytest.approx(wanted)
    assert spike_count_covariance(trains, window=5) == pytest.approx(wanted)


def test_the_shortest_train_sets_the_bins() -> None:
    """Bins that one of the trains does not have are left out for all."""
    result = covariance_matrix([_train([1, 3, 5, 5]), _train([3, 1])], bin_size=5)
    assert result.tolist() == [[2.0, -2.0], [-2.0, 2.0]]


@pytest.mark.parametrize("trains", [[], [_train([3])], [_train([1, 3]), _train([2])]])
def test_a_covariance_needs_two_bins(trains: list[np.ndarray[Any, Any]]) -> None:
    """A single count has no spread around its mean, and no train has no counts."""
    with pytest.raises(ValueError, match="at least two bins"):
        covariance_matrix(trains, bin_size=5)
