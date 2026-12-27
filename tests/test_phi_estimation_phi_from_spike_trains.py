# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integrated information of spike counts

"""``phi_from_spike_trains`` counts spikes in bins and hands the counts to ``phi_star``."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.analysis.phi_estimation import phi_from_spike_trains, phi_star


def test_the_counts_of_whole_bins_are_used() -> None:
    """Trains give the value of their counts; steps after the last whole bin do not count."""
    spikes = (np.random.default_rng(1).random((4, 1007)) < 0.3).astype(np.uint8)
    counts = spikes[:, :1000].reshape(4, 100, 10).sum(axis=2)
    for tau in (1, 2):
        value = phi_from_spike_trains(spikes, 10, tau, "python")
        assert value == phi_star(counts, tau, "python")


def test_a_train_that_repeats_another_shares_its_information() -> None:
    """A copy one bin later tells the past exactly but for the added spikes.

    The counts of the source have the variance ``10 * 0.25`` and the added ones ``10 * 0.09``,
    so the squared correlation is 2.5 / 3.4 and the information ``-ln(1 - 2.5 / 3.4) / 2``. The
    standard error is ``r / sqrt(bins)``.
    """
    rng = np.random.default_rng(2)
    source, added = rng.random((2, 200_000)) < np.array([[0.5], [0.1]])
    follower = np.roll(source, 10).astype(np.int64) + added
    value = phi_from_spike_trains(np.vstack([source, follower]), 10, 1, "python")
    assert value == pytest.approx(-math.log(1 - 2.5 / 3.4) / 2, abs=5 * 0.86 / math.sqrt(20_000))


def test_a_silent_train_and_short_recordings_give_zero() -> None:
    """A train without spikes can be cut off, and three bins are too few for a lag of one."""
    spikes = (np.random.default_rng(3).random((3, 400)) < 0.3).astype(np.uint8)
    assert phi_from_spike_trains(spikes[:, :39]) == 0.0
    spikes[1] = 0
    assert phi_from_spike_trains(spikes) == 0.0


def test_rare_spikes_in_narrow_bins_are_refused() -> None:
    """Counts with a variance of about 0.01 have no entropy above zero; wide bins have."""
    spikes = (np.random.default_rng(4).random((3, 40_000)) < 0.001).astype(np.uint8)
    with pytest.raises(ValueError, match="wider bins"):
        phi_from_spike_trains(spikes, 10, backend="python")
    assert phi_from_spike_trains(spikes, 200, backend="python") < 0.2
