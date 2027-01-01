# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestTrimmedMean from former test_federated_sc.py

"""Focused suite: TestTrimmedMean from former test_federated_sc.py."""

from __future__ import annotations

import numpy as np
import pytest
from sc_neurocore.federated.federated_sc import (
    trimmed_mean,
)


class TestTrimmedMean:
    """The trimmed mean of client updates."""

    def test_removes_extremes(self) -> None:
        """Trimming removes the outlying updates."""
        vecs = [
            np.array([1.0, 1.0]),
            np.array([1.1, 0.9]),
            np.array([0.9, 1.1]),
            np.array([100.0, -100.0]),
            np.array([1.0, 1.0]),
        ]
        result = trimmed_mean(vecs, trim_fraction=0.2)
        assert abs(result[0] - 1.0) < 0.2
        assert abs(result[1] - 1.0) < 0.2

    def test_matches_mean_without_trimming(self) -> None:
        """No trimming gives the plain mean."""
        vecs = [np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.array([11.0, 6.0])]
        result = trimmed_mean(vecs, trim_fraction=0.0)
        np.testing.assert_array_almost_equal(result, np.array([5.0, 4.0]))

    @pytest.mark.parametrize("fraction", [-0.1, 0.5, 1.0, float("nan")])
    def test_a_fraction_that_leaves_nothing_is_refused(self, fraction: float) -> None:
        """Half of the values at each end are all of them."""
        with pytest.raises(ValueError, match="trim_fraction must be at least 0 and below 0.5"):
            trimmed_mean([np.zeros(1)] * 5, trim_fraction=fraction)

    def test_over_trimming_falls_back_to_full_mean(self) -> None:
        """Trimming too many falls back to the full mean."""
        # With two clients the minimum trim of one from each end removes every
        # row, so the aggregator falls back to the untrimmed mean rather than
        # averaging an empty slice.
        vecs = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
        result = trimmed_mean(vecs, trim_fraction=0.1)
        np.testing.assert_array_almost_equal(result, np.array([2.0, 3.0]))
