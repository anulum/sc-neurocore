# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestPermutationEntropyEdge from former test_variability_edge_cases.py

"""Permutation entropy of silent trains and of windows of a single sample."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import permutation_entropy


@pytest.mark.parametrize("steps", [3, 100])
def test_a_silent_train_has_one_pattern(steps: int) -> None:
    """Equal samples are ranked by position, so all windows are the same."""
    assert permutation_entropy(np.zeros(steps, dtype=np.int8)) == 0.0


@pytest.mark.parametrize("delay", [1, 7])
def test_single_samples_have_no_order(delay: int) -> None:
    """An order of 1 gives 0, with the Rust helper and without it."""
    assert permutation_entropy(np.arange(20) % 2, order=1, delay=delay) == 0.0
