# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the coherence of spike trains

"""The coherence of two spike trains against a plain loop and against its expected value."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.analysis.spike_stats import spike_train_coherence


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


class TestSpikeTrainCoherence:
    """The coherence of two spike trains."""

    def test_it_equals_the_average_over_segments(self) -> None:
        """A given segment length equals a loop over the segments."""
        rng = np.random.default_rng(11)
        train_a = (rng.random(1000) < 0.2).astype(np.uint8)
        train_b = train_a | (rng.random(1000) < 0.1).astype(np.uint8)
        coherence, freqs = spike_train_coherence(train_a, train_b, segment=101)
        assert freqs == pytest.approx(np.arange(51) / 0.101)
        assert coherence == pytest.approx(_by_hand(train_a, train_b, 101), rel=1e-9)

    def test_a_train_with_itself_gives_one(self) -> None:
        """A train is fully coherent with itself."""
        train = (np.random.default_rng(13).random(900) < 0.2).astype(np.uint8)
        coherence, _ = spike_train_coherence(train, train)
        assert coherence == pytest.approx(1.0)

    def test_a_thinned_copy_has_the_expected_coherence(self) -> None:
        """A copy that keeps each spike with probability q has q (1 - p) / (1 - q p)."""
        rng = np.random.default_rng(17)
        p, q = 0.1, 0.5
        train = (rng.random(1 << 17) < p).astype(np.uint8)
        copy = train * (rng.random(train.size) < q)
        coherence, _ = spike_train_coherence(train, copy, segment=128)
        assert coherence[2:-2].mean() == pytest.approx(q * (1 - p) / (1 - q * p), abs=0.01)

    def test_independent_trains_are_not_coherent(self) -> None:
        """Without a relation the coherence stays near 1 divided by the number of segments."""
        rng = np.random.default_rng(19)
        train_a, train_b = (rng.random((2, 1 << 15)) < 0.1).astype(np.uint8)
        coherence, _ = spike_train_coherence(train_a, train_b, segment=128)
        assert coherence.max() < 0.05

    def test_trains_too_short_for_segments_have_no_coherence(self) -> None:
        """Eight shared samples cannot be cut into eight segments."""
        coherence, freqs = spike_train_coherence(np.ones(8), np.zeros(9))
        assert (coherence.size, freqs.size) == (0, 0)
