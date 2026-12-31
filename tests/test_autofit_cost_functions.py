# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestCostFunctions from former test_autofit.py

"""Read the costs of a fit from recordings whose distance to the model is known by hand.

The model is an integer cell that adds up its drive. It has no parameter that a fit searches
and no time step, so its trace is the running sum of the drive.
"""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.autofit import fit

_CELL = ["TrueNorthNeuron"]


def test_a_recording_of_two_levels_costs_what_a_silent_cell_misses() -> None:
    """Without a drive the cell stays at zero and misses all six spikes."""
    recording = np.tile([-1.0, 1.0], 6)
    (result,) = fit(recording, np.zeros(12), dt=1.0, candidates=_CELL)
    assert result.params == {}
    assert not result.simulated_voltage.any()
    assert (result.target_features["spike_count"], result.model_features["spike_count"]) == (6, 0)
    assert result.rmse == 1.0
    # Every spike is missed, and rest is half the range of the recording away.
    assert result.feature_error == (1.0 + 0.5) / 2
    # The distance is one standard deviation of the recording, and both halves weigh the same.
    assert result.combined_score == 0.5 * 1.0 + 0.5 * 0.75


def test_a_spike_that_the_recording_does_not_have_costs_as_much_as_missing_all() -> None:
    """One unit of drive lifts the cell over the threshold once, and the recording is flat."""
    drive = np.zeros(40)
    drive[10] = 1.0
    (result,) = fit(np.zeros(40), drive, dt=1.0, candidates=_CELL)
    assert (result.target_features["spike_count"], result.model_features["spike_count"]) == (0, 1)
    assert result.feature_error == (1.0 + 0.0) / 2


def test_a_wrong_interval_costs_its_share_of_the_recorded_one() -> None:
    """The recording crosses zero every 30 ms, the cell every 20 ms, and both rest at -1."""
    recording = np.tile(np.repeat([-1.0, 1.0], 15), 4)
    trace = np.tile(np.repeat([-1.0, 1.0], 10), 6)
    (result,) = fit(recording, np.diff(trace, prepend=0.0), dt=1.0, candidates=_CELL)
    np.testing.assert_array_equal(result.simulated_voltage, trace)
    target, model = result.target_features, result.model_features
    assert (target["spike_count"], target["mean_isi"]) == (4, 30.0)
    assert (model["spike_count"], model["mean_isi"]) == (6, 20.0)
    assert result.feature_error == pytest.approx((2 / 4 + 10 / 30 + 0.0) / 3)
