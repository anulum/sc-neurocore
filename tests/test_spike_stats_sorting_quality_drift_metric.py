# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the drift of the spike amplitude

"""The drift of the spike amplitude against values by hand."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats.sorting_quality import drift_metric


def _waveforms(amplitudes: list[float]) -> np.ndarray[tuple[int, int], np.dtype[np.float64]]:
    """Return one waveform per amplitude, with a negative peak."""
    return np.outer(amplitudes, [0.0, -1.0, 0.5])


def test_step_of_the_amplitude() -> None:
    """Ten spikes of 1 and nine of 3 in ten parts give (3 - 1) / 2."""
    waveforms = _waveforms([1.0] * 10 + [3.0] * 9)
    assert drift_metric(waveforms, np.arange(19.0)) == pytest.approx(1.0, rel=1e-12)


def test_order_of_the_spikes_does_not_matter() -> None:
    """The timestamps put the spikes in order."""
    amplitudes = np.linspace(1.0, 2.0, 40)
    order = np.random.default_rng(9).permutation(40)
    shuffled = drift_metric(_waveforms(list(amplitudes[order])), order.astype(np.float64))
    # Parts of four spikes: the first and the last mean lie 36 steps of 1/39 apart about 1.5.
    assert shuffled == pytest.approx(36.0 / 39.0 / 1.5, rel=1e-12)


def test_constant_amplitude() -> None:
    """Equal waveforms do not drift, and neither do flat ones."""
    assert drift_metric(np.ones((20, 10)), np.arange(20.0)) == 0.0
    assert drift_metric(np.zeros((20, 10)), np.arange(20.0)) == 0.0


def test_too_few() -> None:
    """Fewer spikes than parts give NaN."""
    assert np.isnan(drift_metric(np.ones((5, 10)), np.arange(5.0)))


def test_a_time_for_each_spike() -> None:
    """A number of timestamps other than that of the waveforms is refused."""
    with pytest.raises(ValueError, match="timestamps"):
        drift_metric(np.ones((20, 10)), np.arange(19.0))
