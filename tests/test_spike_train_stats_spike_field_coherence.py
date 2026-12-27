# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the spike-field coherence

"""The spike-field coherence against a plain loop and against its expected value."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import spike_field_coherence


def _by_hand(x: np.ndarray[Any, Any], y: np.ndarray[Any, Any], size: int) -> np.ndarray[Any, Any]:
    """Average the spectra of half-overlapping Hann segments in a plain loop."""
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)
    cross = np.zeros(size // 2 + 1, dtype=np.complex128)
    power_x, power_y = np.zeros(size // 2 + 1), np.zeros(size // 2 + 1)
    for start in range(0, x.size - size + 1, size - size // 2):
        a, b = x[start : start + size].astype(float), y[start : start + size].astype(float)
        fa, fb = np.fft.rfft((a - a.mean()) * window), np.fft.rfft((b - b.mean()) * window)
        cross += np.conj(fa) * fb
        power_x += np.abs(fa) ** 2
        power_y += np.abs(fb) ** 2
    result: np.ndarray[Any, Any] = np.abs(cross) ** 2 / (power_x * power_y)
    return result


class TestSpikeFieldCoherence:
    """Spike-field coherence with an LFP."""

    def test_it_equals_the_average_over_segments(self) -> None:
        """The default of eight segments equals a loop over them, frequency by frequency."""
        rng = np.random.default_rng(3)
        train = (rng.random(900) < 0.1).astype(np.uint8)
        lfp = rng.normal(size=900) + 2.0 * train
        coherence, freqs = spike_field_coherence(train, lfp, dt=0.002)
        assert freqs == pytest.approx(np.arange(101) * 2.5)
        assert coherence == pytest.approx(_by_hand(train, lfp, 200), rel=1e-9)

    def test_a_shared_part_gives_its_share_of_the_power(self) -> None:
        """An LFP with as much noise power as spike power has the coherence 1/2."""
        rng = np.random.default_rng(5)
        train = (rng.random(1 << 17) < 0.1).astype(np.uint8)
        noise = rng.normal(scale=np.sqrt(0.1 * 0.9), size=train.size)
        coherence, _ = spike_field_coherence(train, train + noise, segment=128)
        assert coherence[2:-2] == pytest.approx(0.5, abs=0.08)
        assert coherence[2:-2].mean() == pytest.approx(0.5, abs=0.01)

    def test_independent_signals_are_not_coherent(self) -> None:
        """Without a relation the coherence stays near 1 divided by the number of segments."""
        rng = np.random.default_rng(7)
        train = (rng.random(1 << 15) < 0.1).astype(np.uint8)
        coherence, _ = spike_field_coherence(train, rng.normal(size=train.size), segment=128)
        assert coherence.max() < 0.05

    def test_a_silent_train_has_no_coherence(self) -> None:
        """Where a signal has no power the coherence is 0 and not undefined."""
        lfp = np.sin(np.arange(90) / 3.0)
        coherence, freqs = spike_field_coherence(np.zeros(90, dtype=np.uint8), lfp)
        assert coherence.tolist() == [0.0] * freqs.size == [0.0] * 11

    @pytest.mark.parametrize("segment", [0, 1, 61, 90])
    def test_a_segment_that_does_not_fit_twice_is_refused(self, segment: int) -> None:
        """One segment alone would give the coherence 1 at every frequency."""
        with pytest.raises(ValueError, match="fit twice into 90 samples"):
            spike_field_coherence(np.ones(90), np.arange(90.0), segment=segment)
