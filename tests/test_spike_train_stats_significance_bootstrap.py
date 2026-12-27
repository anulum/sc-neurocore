# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSignificanceBootstrap from former test_spike_train_stats.py

"""The permutation test of two trains against all divisions of a small sample."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import significance_bootstrap


def _difference(a: np.ndarray[Any, Any], b: np.ndarray[Any, Any]) -> float:
    """Return the difference of the two spike counts."""
    return float(a.sum() - b.sum())


def test_the_p_value_is_the_share_of_the_divisions_that_differ_as_much() -> None:
    """Counts 5 and 2 in 6 and 5 steps: all 462 divisions of the 11 steps give the share."""
    a, b = np.array([1, 1, 1, 1, 1, 0]), np.array([1, 1, 0, 0, 0])
    steps = np.concatenate([a, b])
    differences = [
        2 * int(steps[list(chosen)].sum()) - int(steps.sum())
        for chosen in combinations(range(11), 6)
    ]
    share = sum(abs(d) >= 3 for d in differences) / len(differences)
    assert 0.1 < share < 0.5
    observed, p_value = significance_bootstrap(_difference, a, b, n_surrogates=4000)
    assert observed == 3.0
    # Four standard errors of a share among 4000 mixtures.
    assert p_value == pytest.approx(share, abs=4 * math.sqrt(share * (1 - share) / 4000))


def test_the_p_value_is_never_zero() -> None:
    """Of 50 mixtures none is as extreme as 40 spikes against none, which leaves 1 / 51."""
    _, p_value = significance_bootstrap(_difference, np.ones(40), np.zeros(40), n_surrogates=50)
    assert p_value == pytest.approx(1 / 51)


def test_the_seed_fixes_the_p_value() -> None:
    """The same seed gives the same mixtures."""
    a, b = np.random.default_rng(12).random((2, 60)) < 0.3
    first = significance_bootstrap(_difference, a, b, seed=5)
    assert first == significance_bootstrap(_difference, a, b, seed=5)
