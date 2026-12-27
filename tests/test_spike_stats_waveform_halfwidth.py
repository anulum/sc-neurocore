# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestHalfwidth from former test_spike_stats_waveform.py

"""The width of a spike at half amplitude against values by hand and a Gaussian trough."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.waveform import waveform_halfwidth


def test_both_crossings_lie_between_the_samples() -> None:
    """The lines from -0.4 to -0.8 cross -0.5 after a quarter: 4.75 - 1.25 = 3.5 samples."""
    waveform = np.array([0.0, -0.4, -0.8, -1.0, -0.8, -0.4, 0.0])
    assert waveform_halfwidth(waveform, dt=0.1) == pytest.approx(0.35)


@pytest.mark.parametrize("shift", [0.0, 0.3, 0.5])
def test_a_gaussian_trough_has_its_width_wherever_the_samples_lie(shift: float) -> None:
    """The width at half depth is 2 sqrt(2 ln 2) standard deviations."""
    samples = np.arange(100)
    waveform = -np.exp(-0.5 * ((samples - 50 - shift) / 10) ** 2)
    # A straight line between two samples is off by at most 0.19 / 10^2 / 8 there, where the slope
    # is 0.59 / 10 per sample: 0.004 samples for each crossing. The samples miss the true depth by
    # up to 0.5^2 / 2 / 10^2, which moves both by half of that over the same slope: 0.011 samples.
    wanted = 2 * math.sqrt(2 * math.log(2)) * 10
    assert waveform_halfwidth(waveform, dt=1.0) == pytest.approx(wanted, abs=0.03)


def test_a_later_dip_does_not_count() -> None:
    """The width belongs to the trough, not to a second dip after the baseline is back."""
    assert waveform_halfwidth(np.array([0.0, -1.0, 0.0, -0.6, 0.0]), dt=1.0) == pytest.approx(1.0)


def test_a_trough_of_one_sample_has_a_width() -> None:
    """From 0.5 to -0.1 the line crosses -0.05 at 11/12, which leaves 1/6 of a sample."""
    waveform = np.array([1.0, 0.5, -0.1, 0.5, 1.0])
    assert waveform_halfwidth(waveform, dt=1.0) == pytest.approx(1 / 6)


def test_raw_samples_of_16_bits_do_not_overflow() -> None:
    """The steps 30000 and 50000 cross -15000 at 0.5 and at 1.3."""
    waveform = np.array([0, -30000, 20000], dtype=np.int16)
    assert waveform_halfwidth(waveform, dt=1.0) == pytest.approx(0.8)


@pytest.mark.parametrize(
    "waveform",
    [
        [5.0, 4.0, 3.0, 4.0, 5.0],
        [0.0, 0.0, 0.0],
        [-1.0, -0.2, 0.0],
        [0.0, -0.2, -1.0],
        [0.0, -0.8, -1.0, -0.6],
    ],
)
def test_without_two_crossings_there_is_no_width(waveform: list[float]) -> None:
    """A waveform above zero and one cut off at half of its depth or below give NaN."""
    assert np.isnan(waveform_halfwidth(np.array(waveform)))
