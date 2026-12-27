# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSigmaDeltaEncode from former test_encoding_zoo.py

"""Sigma-delta coding: its spikes follow the signal, and their sum gives it back."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.encoding import sigma_delta_encode


class TestSigmaDeltaEncode:
    """Sigma-delta encoding."""

    def test_1d(self) -> None:
        """A 1-D signal gives one column of zeros and ones."""
        signal = np.sin(np.linspace(0, 4 * np.pi, 100))
        spikes = sigma_delta_encode(signal, threshold=0.2)
        assert spikes.shape == (100, 1)
        assert set(np.unique(spikes)) == {0, 1}

    def test_2d(self) -> None:
        """Each column of a 2-D signal is encoded by itself."""
        signal = np.random.default_rng(0).random((50, 3))
        spikes = sigma_delta_encode(signal, threshold=0.1, signed=True)
        for channel in range(3):
            alone = sigma_delta_encode(signal[:, channel], threshold=0.1, signed=True)
            np.testing.assert_array_equal(spikes[:, channel], alone[:, 0])


def test_a_jump_of_five_thresholds_gives_five_spikes() -> None:
    """A jump is made up for by one spike for each threshold, and then all is silent."""
    signal = np.concatenate([np.zeros(10), np.full(30, 1.25)])
    spikes = sigma_delta_encode(signal, threshold=0.25, signed=True)[:, 0]
    np.testing.assert_array_equal(np.flatnonzero(spikes), np.arange(10, 15))
    assert spikes.sum() == 5
    fall = sigma_delta_encode(-signal, threshold=0.25, signed=True)[:, 0]
    np.testing.assert_array_equal(fall, -spikes)


@pytest.mark.parametrize("threshold", [0.05, 0.2, 0.5])
def test_the_sum_of_the_signed_spikes_follows_a_slow_signal(threshold: float) -> None:
    """The receiver stays less than a threshold from a signal without larger steps."""
    time = np.linspace(0, 1, 400)
    signal = np.stack([np.sin(2 * np.pi * time), time, -0.7 * time], axis=1)
    assert np.abs(np.diff(signal, axis=0)).max() < threshold
    spikes = sigma_delta_encode(signal, threshold=threshold, signed=True)
    received = threshold * np.cumsum(spikes, axis=0)
    assert np.abs(received - signal).max() < threshold


def test_without_signs_only_the_steps_of_the_spikes_are_kept() -> None:
    """The unsigned spikes are those with a sign, all of them one."""
    signal = np.cos(np.linspace(0, 9, 120))
    signed = sigma_delta_encode(signal, threshold=0.1, signed=True)
    assert set(np.unique(signed)) == {-1, 0, 1}
    np.testing.assert_array_equal(sigma_delta_encode(signal, threshold=0.1), np.abs(signed))
