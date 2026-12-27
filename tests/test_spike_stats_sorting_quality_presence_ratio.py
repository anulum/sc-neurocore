# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the presence ratio

"""The presence ratio against parts counted by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import presence_ratio


def test_silent_half() -> None:
    """A unit that fires in every part of the first half only is present in half of the parts."""
    train = np.zeros(1000, dtype=np.int8)
    train[:500:10] = 1
    assert presence_ratio(train) == 0.5


def test_parts_that_do_not_divide_the_recording() -> None:
    """In 250 steps every fifth one spikes, which is every second of 100 parts of 2.5 steps."""
    train = np.zeros(250, dtype=np.int8)
    train[::5] = 1
    assert presence_ratio(train, n_bins=100) == 0.5


def test_last_spike_counts() -> None:
    """A spike in the last step falls into the last part."""
    train = np.zeros(107, dtype=np.int8)
    train[-1] = 1
    assert presence_ratio(train, n_bins=10) == 0.1


def test_fewer_steps_than_parts() -> None:
    """A train of five steps with two spikes is present in two of five."""
    assert presence_ratio(np.array([1, 0, 0, 1, 0])) == 0.4


def test_no_spikes() -> None:
    """A silent or empty train is never present."""
    assert presence_ratio(np.zeros(100, dtype=np.int8)) == 0.0
    assert presence_ratio(np.array([])) == 0.0


def test_no_parts() -> None:
    """The recording must have at least one part."""
    with pytest.raises(ValueError, match="n_bins"):
        presence_ratio(np.ones(10), n_bins=0)
