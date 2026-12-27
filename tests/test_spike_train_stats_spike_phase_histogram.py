# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the spike-phase histogram

"""The histogram of spike phases against phases that are known exactly."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import spike_phase_histogram

#: Ten whole periods of a 10 Hz cosine; sample ``k`` has the phase ``2 pi k / 100``.
LFP = np.cos(2 * np.pi * np.arange(1000) / 100)


class TestSpikePhaseHistogram:
    """The histogram of spike phases in an LFP."""

    def test_each_spike_falls_into_the_bin_of_its_phase(self) -> None:
        """Samples 1, 26 and 76 of a period lie at 3.6, 93.6 and -86.4 degrees."""
        train = np.zeros(1000, dtype=np.uint8)
        train[1::100] = 1
        train[26:526:100] = 1
        train[76:276:100] = 1
        hist, centers = spike_phase_histogram(train, LFP, n_bins=18)
        degrees = np.rad2deg(centers).round().astype(int).tolist()
        assert degrees == list(range(-170, 180, 20))
        found = {degree: int(count) for degree, count in zip(degrees, hist, strict=True) if count}
        assert found == {-90: 2, 10: 10, 90: 5}

    def test_the_signal_may_be_longer_than_the_train(self) -> None:
        """Only the shared samples count."""
        train = np.zeros(500, dtype=np.uint8)
        train[1::100] = 1
        hist, _ = spike_phase_histogram(train, LFP, n_bins=4)
        assert hist.tolist() == [0, 0, 5, 0]

    def test_a_constant_signal_is_refused(self) -> None:
        """A constant signal has no phase."""
        with pytest.raises(ValueError, match="constant"):
            spike_phase_histogram(np.ones(10, dtype=np.uint8), np.zeros(10))
