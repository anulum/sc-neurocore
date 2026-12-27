# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Bootstrap and permutation significance testing

"""Permutation test of a statistic of two spike trains."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np


def significance_bootstrap(
    statistic_func: Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], float],
    train_a: np.ndarray[Any, Any],
    train_b: np.ndarray[Any, Any],
    n_surrogates: int = 200,
    seed: int = 42,
) -> tuple[float, float]:
    """Test with permutations whether a statistic of two trains is larger than by chance.

    The samples of both trains are put together, mixed and divided again into two trains of the
    old lengths. This is a permutation test and not a bootstrap: samples are drawn without
    replacement. Its null hypothesis is that all samples are exchangeable, so a difference of the
    rates and an order in time inside a train count against it as well as a bond between the trains.
    The p-value ``(b + 1) / (n_surrogates + 1)``, with ``b`` mixtures at least as far from zero as
    the data, is never zero (Phipson & Smyth 2010, doi:10.2202/1544-6115.1585).

    Parameters
    ----------
    statistic_func : Callable[[np.ndarray[Any, Any], np.ndarray[Any, Any]], float]
        The statistic of two trains.
    train_a : np.ndarray[Any, Any]
        First train.
    train_b : np.ndarray[Any, Any]
        Second train.
    n_surrogates : int, default=200
        Number of mixtures. The smallest p-value is ``1 / (n_surrogates + 1)``.
    seed : int, default=42
        Seed of the mixtures.

    Returns
    -------
    observed : float
        The statistic of the two trains.
    p_value : float
        Two-sided p-value.
    """
    observed = statistic_func(train_a, train_b)
    rng = np.random.default_rng(seed)
    combined = np.concatenate([train_a, train_b])
    n_a = train_a.size
    count_extreme = 0
    for _ in range(n_surrogates):
        perm = rng.permutation(combined.size)
        surr_a = combined[perm[:n_a]]
        surr_b = combined[perm[n_a:]]
        surr_val = statistic_func(surr_a, surr_b)
        if abs(surr_val) >= abs(observed):
            count_extreme += 1
    p_value = (count_extreme + 1) / (n_surrogates + 1)
    return float(observed), float(p_value)
