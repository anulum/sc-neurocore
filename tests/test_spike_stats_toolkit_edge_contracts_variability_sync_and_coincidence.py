# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (sync_and_coincidence) from former test_spike_stats_toolkit_edge_contracts_variability.py

"""Edge contracts of the recovery slope of a waveform and of Bayesian decoding with one class."""

from __future__ import annotations

import numpy as np

from sc_neurocore.analysis.spike_stats.decoding import bayesian_decode
from sc_neurocore.analysis.spike_stats.waveform import waveform_recovery_slope


def test_recovery_slope_peak_at_end() -> None:
    """The recovery slope of a waveform peaking at its last sample is NaN."""
    assert np.isnan(waveform_recovery_slope(np.array([0.0, 0.5, 1.0])))


def test_bayesian_decode_single_entry() -> None:
    """Bayesian decoding with a single tuning entry returns class 0."""
    assert bayesian_decode(np.array([5.0]), np.array([[5.0]])) == 0
