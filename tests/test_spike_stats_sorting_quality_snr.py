# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the signal-to-noise ratio of waveforms

"""The signal-to-noise ratio against a value by hand and a known noise."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import snr


def test_value_by_hand() -> None:
    """A mean from -2 to 1 and residuals of 1/2 on all samples give 3 / (2 * 1/2)."""
    mean = np.array([0.0, -2.0, 1.0, 0.0])
    assert snr(np.array([mean + 0.5, mean - 0.5])) == pytest.approx(3.0, rel=1e-12)


def test_known_noise() -> None:
    """A sine of amplitude 1 in noise of 0.1 gives 2 / 0.2."""
    rng = np.random.default_rng(5)
    mean = np.sin(np.linspace(0.0, 2.0 * np.pi, 41))
    # The mean of 4000 waveforms is off by 0.0016, and its extremes by some of that.
    ratio = snr(mean + rng.normal(0.0, 0.1, (4000, 41)))
    assert ratio == pytest.approx(10.0, abs=0.1)


def test_offset_does_not_count() -> None:
    """A constant added to all samples leaves the ratio as it is."""
    waveforms = np.random.default_rng(6).normal(size=(20, 30))
    assert snr(waveforms + 100.0) == pytest.approx(snr(waveforms), rel=1e-9)


def test_no_noise() -> None:
    """Equal waveforms give infinity, and flat ones NaN."""
    assert snr(np.tile([0.0, 1.0, -1.0], (3, 1))) == np.inf
    assert np.isnan(snr(np.ones((5, 10))))


def test_too_few() -> None:
    """One waveform has no noise to measure."""
    assert np.isnan(snr(np.array([[1.0, 2.0, 3.0]])))
