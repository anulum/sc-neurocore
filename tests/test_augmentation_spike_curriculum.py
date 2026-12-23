# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeCurriculum from former test_augmentation.py

"""Focused suite: TestSpikeCurriculum from former test_augmentation.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.augmentation import SpikeCurriculum
from tests.augmentation_support import (
    _make_spikes,
)


class TestSpikeCurriculum:
    """The spike training curriculum."""

    def test_timesteps_progression(self) -> None:
        """The number of time steps grows from 10 to 200."""
        c = SpikeCurriculum(total_epochs=100, start_timesteps=10, end_timesteps=200)
        assert c.timesteps(0) == 10
        t_mid = c.timesteps(50)
        assert 10 < t_mid <= 200
        t_end = c.timesteps(100)
        assert t_end == 200

    def test_rate_scale_progression(self) -> None:
        """The rate scale falls from 3 to 1."""
        c = SpikeCurriculum(
            total_epochs=100,
            start_rate_scale=3.0,
            end_rate_scale=1.0,
            warmup_fraction=0.5,
        )
        assert c.rate_scale(0) == 3.0
        assert c.rate_scale(100) == 1.0
        assert 1.0 < c.rate_scale(25) < 3.0

    def test_noise_progression(self) -> None:
        """The noise rate grows from 0 to 0.1."""
        c = SpikeCurriculum(
            total_epochs=100,
            start_noise=0.0,
            end_noise=0.1,
            warmup_fraction=0.5,
        )
        assert c.noise_rate(0) == 0.0
        assert c.noise_rate(100) == 0.1

    def test_apply_to_spikes_truncate(self) -> None:
        """A short schedule truncates a long raster."""
        c = SpikeCurriculum(total_epochs=100, start_timesteps=5, end_timesteps=50)
        spikes = _make_spikes(T=100)
        out = c.apply_to_spikes(spikes, epoch=0)
        assert out.shape[0] == 5

    def test_apply_to_spikes_pad(self) -> None:
        """A long schedule pads a short raster."""
        c = SpikeCurriculum(total_epochs=100, start_timesteps=50, end_timesteps=50)
        spikes = _make_spikes(T=10)
        out = c.apply_to_spikes(spikes, epoch=0)
        assert out.shape[0] == 50

    def test_apply_rate_amplification(self) -> None:
        """The first epoch doubles the spikes and keeps the recorded ones."""
        c = SpikeCurriculum(
            total_epochs=100,
            start_timesteps=20,
            end_timesteps=20,
            start_rate_scale=2.0,
            end_rate_scale=1.0,
            warmup_fraction=0.5,
        )
        spikes = _make_spikes(T=20, N=500, rate=0.1)
        out = c.apply_to_spikes(spikes, epoch=0, seed=7)
        assert (out >= spikes).all()
        assert out.sum() == pytest.approx(2 * spikes.sum(), rel=0.1)

    def test_the_first_epoch_still_shows_the_input(self) -> None:
        """With the default schedule two inputs differ, and silence stays silence."""
        c = SpikeCurriculum(total_epochs=100)
        left, right = np.zeros((10, 4), dtype=np.int8), np.zeros((10, 4), dtype=np.int8)
        left[::3, :2] = right[::3, 2:] = 1
        shown = c.apply_to_spikes(left, epoch=0), c.apply_to_spikes(right, epoch=0)
        assert not shown[0][:, 2:].any() and not shown[1][:, :2].any()
        assert not c.apply_to_spikes(np.zeros((10, 4)), epoch=0).any()

    def test_schedule_summary(self) -> None:
        """The schedule summary lists epochs and rate scales."""
        c = SpikeCurriculum(total_epochs=50, start_timesteps=10, end_timesteps=100)
        s = c.schedule_summary()
        assert "Epoch" in s
        assert "Rate Scale" in s

    def test_warmup_zero(self) -> None:
        """Without warm-up the end time steps apply at once."""
        c = SpikeCurriculum(total_epochs=100, warmup_fraction=0.0)
        assert c.timesteps(0) == c.end_timesteps

    def test_rate_scale_below_one_drops_spikes(self) -> None:
        """A rate scale below 1 keeps each spike with that probability, so a full raster loses some."""
        cur = SpikeCurriculum(
            total_epochs=10,
            start_timesteps=50,
            end_timesteps=50,
            start_rate_scale=0.5,
            end_rate_scale=0.5,
            start_noise=0.0,
            end_noise=0.0,
        )
        out = cur.apply_to_spikes(np.ones((50, 20)), epoch=0, seed=3)
        assert out.shape == (50, 20)
        assert 0 < out.sum() < out.size

    def test_positive_noise_adds_spikes_to_a_silent_raster(self) -> None:
        """A positive noise rate adds spikes to an all-zero raster."""
        cur = SpikeCurriculum(
            total_epochs=10,
            start_timesteps=50,
            end_timesteps=50,
            start_rate_scale=1.0,
            end_rate_scale=1.0,
            start_noise=0.2,
            end_noise=0.2,
        )
        out = cur.apply_to_spikes(np.zeros((50, 20)), epoch=0, seed=3)
        assert out.sum() > 0
