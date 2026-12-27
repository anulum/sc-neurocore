# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRescaledRangeDegenerateScale from former test_variability_edge_cases.py

"""The rescaled range with the smallest windows there are."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.variability import rescaled_range


def test_windows_of_one_step_are_passed_over() -> None:
    """One step has no spread; the next windows have two and three steps, and so on."""
    train = np.arange(300) % 3 == 0
    assert rescaled_range(train, min_window=1) == rescaled_range(train, min_window=2)


@pytest.mark.parametrize("min_window", [0, -3])
def test_a_window_without_steps_is_refused(min_window: int) -> None:
    """There is nothing to measure in it."""
    with pytest.raises(ValueError, match=f"min_window must be at least 1, got {min_window}"):
        rescaled_range(np.arange(100) % 2, min_window)
