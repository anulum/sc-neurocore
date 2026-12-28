# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSpikeLevelDP from former test_privacy.py

"""Focused suite: TestSpikeLevelDP from former test_privacy.py."""

from __future__ import annotations

import math
from itertools import product

import numpy as np
import pytest
from sc_neurocore.privacy import (
    PrivacyAccountant,
    SpikeLevelDP,
)


class TestSpikeLevelDP:
    """Spike-level differential privacy mechanisms."""

    def test_randomized_response(self) -> None:
        """Randomised response keeps the shape and flips some spikes."""
        dp = SpikeLevelDP(epsilon=1.0, mechanism="randomized_response", seed=42)
        spikes = np.ones((20, 10), dtype=np.int8)
        private = dp.privatize(spikes)
        assert private.shape == spikes.shape
        # Some bits should be flipped
        assert not np.array_equal(private, spikes)

    def test_subsampling(self) -> None:
        """Subsampling never adds spikes."""
        dp = SpikeLevelDP(epsilon=1.0, mechanism="subsampling", seed=42)
        spikes = np.ones((20, 10), dtype=np.int8)
        private = dp.privatize(spikes)
        assert private.sum() <= spikes.sum()

    def test_high_epsilon_low_noise(self) -> None:
        """A high epsilon keeps most spikes unchanged."""
        dp = SpikeLevelDP(epsilon=10.0, mechanism="randomized_response", seed=42)
        spikes = np.ones((20, 10), dtype=np.int8)
        private = dp.privatize(spikes)
        # High epsilon = low noise, most bits preserved
        agreement = (private == spikes).mean()
        assert agreement > 0.9

    def test_low_epsilon_high_noise(self) -> None:
        """A low epsilon changes many spikes."""
        dp = SpikeLevelDP(epsilon=0.1, mechanism="randomized_response", seed=42)
        spikes = np.ones((20, 10), dtype=np.int8)
        private = dp.privatize(spikes)
        # Low epsilon = high noise, nearly random
        agreement = (private == spikes).mean()
        assert agreement < 0.8

    def test_per_step_epsilon(self) -> None:
        """The per-step epsilon equals the configured epsilon."""
        dp = SpikeLevelDP(epsilon=2.0)
        assert dp.per_step_epsilon == 2.0

    def test_unknown_mechanism(self) -> None:
        """An unknown mechanism name is rejected."""
        with pytest.raises(ValueError):
            SpikeLevelDP(mechanism="unknown")

    def test_1d_input(self) -> None:
        """A one-dimensional spike vector keeps its shape."""
        dp = SpikeLevelDP(epsilon=1.0, seed=42)
        spikes = np.array([1, 0, 1, 1, 0], dtype=np.int8)
        private = dp.privatize(spikes)
        assert private.shape == (5,)

    @pytest.mark.parametrize("epsilon", [0.1, 1.0, 5.0])
    def test_epsilon_covers_one_spike_and_no_more(self, epsilon: float) -> None:
        """The largest ratio of output probabilities is e^epsilon for one changed spike, e^(3 epsilon) for three."""
        flip = SpikeLevelDP(epsilon=epsilon).flip_prob

        def chance(output: tuple[int, ...], spikes: tuple[int, ...]) -> float:
            return math.prod(flip if a != b else 1 - flip for a, b in zip(output, spikes))

        outputs = list(product((0, 1), repeat=3))
        for other, changed in (((1, 0, 0), 1), ((1, 1, 1), 3)):
            worst = max(chance(output, other) / chance(output, (0, 0, 0)) for output in outputs)
            assert math.log(worst) == pytest.approx(changed * epsilon)

    def test_subsampling_costs_everything(self) -> None:
        """A spike that comes through proves a spike, so the budget is gone after one step."""
        dp = SpikeLevelDP(epsilon=0.1, mechanism="subsampling")
        silent = dp.privatize(np.zeros((100, 10), dtype=np.int8))
        assert not silent.any()
        assert dp.privatize(np.ones((100, 10), dtype=np.int8)).any()
        accountant = PrivacyAccountant(target_epsilon=1e300)
        accountant.record_step(dp.per_step_epsilon)
        assert accountant.budget_exhausted

    def test_without_a_seed_the_noise_does_not_repeat(self) -> None:
        """A fixed seed repeats the noise; None draws a new one."""
        spikes = np.zeros((100, 10), dtype=np.int8)

        def noise(seed: int | None) -> bytes:
            return SpikeLevelDP(seed=seed).privatize(spikes).tobytes()

        assert noise(7) == noise(7)
        assert noise(None) != noise(None)

    @pytest.mark.parametrize("mechanism", ["randomized_response", "subsampling"])
    @pytest.mark.parametrize("value", [2, 256, -1, 0.9, np.nan])
    def test_counts_and_rates_are_refused(self, mechanism: str, value: float) -> None:
        """The guarantee is one for bits, so nothing else gets the noise."""
        dp = SpikeLevelDP(epsilon=1.0, mechanism=mechanism)
        with pytest.raises(ValueError, match="spikes must contain only 0/1 bits"):
            dp.privatize(np.array([[0, 1], [value, 1]]))

    @pytest.mark.parametrize("mechanism", ["randomized_response", "subsampling"])
    def test_a_raster_without_steps_stays_empty(self, mechanism: str) -> None:
        """There is nothing to put noise on."""
        dp = SpikeLevelDP(epsilon=1.0, mechanism=mechanism)
        assert dp.privatize(np.zeros((0, 4), dtype=np.int8)).shape == (0, 4)
