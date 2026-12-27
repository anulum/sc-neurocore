# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSleepConsolidation from former test_homeostasis.py

"""Focused suite: TestSleepConsolidation from former test_homeostasis.py."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from sc_neurocore.homeostasis import (
    SleepConsolidation,
)
from typing import (
    cast,
)


class TestSleepConsolidation:
    """Sleep-time consolidation of weights."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("decay_exponent", -0.1),
            ("decay_exponent", float("nan")),
            ("decay_exponent", 1.1),
            ("decay_exponent", True),
            ("noise_amplitude", -0.01),
            ("noise_amplitude", float("inf")),
            ("noise_amplitude", True),
            ("duration_fraction", 0.0),
            ("duration_fraction", 1.1),
            ("duration_fraction", float("nan")),
            ("duration_fraction", True),
            ("target_weight", 0.0),
            ("target_weight", float("inf")),
            ("target_weight", True),
        ],
    )
    def test_invalid_sleep_parameters_fail_closed(self, field: str, value: float) -> None:
        """Each invalid sleep parameter is rejected."""
        kwargs: dict[str, float] = {
            "decay_exponent": 0.5,
            "noise_amplitude": 0.01,
            "duration_fraction": 0.1,
            "target_weight": 0.2,
        }
        kwargs[field] = value
        with pytest.raises(ValueError, match=field):
            SleepConsolidation(**kwargs)

    def test_weights_go_towards_the_target_from_both_sides(self) -> None:
        """Equation 4 of the paper: a small weight grows, a large one shrinks, both keep their sign."""
        sleep = SleepConsolidation(decay_exponent=0.9, noise_amplitude=0.0, target_weight=0.5)
        (rested,) = sleep.apply([np.array([[0.1, 1.0], [-0.1, 0.0], [0.5, -1.0]])])
        small, large = 0.5 * 0.2**0.9, 0.5 * 2.0**0.9
        np.testing.assert_allclose(rested, [[small, large], [-small, 0.0], [0.5, -large]])
        assert small > 0.1 and large < 1.0

    def test_phases_of_several_steps_multiply_their_exponents(self) -> None:
        """Ten steps with an exponent are one phase with its tenth power, as the text says."""
        weights = [np.array([0.03, 0.4, -2.0])]
        one = SleepConsolidation(decay_exponent=0.97, noise_amplitude=0.0)
        for _ in range(10):
            weights = one.apply(weights)
        whole = SleepConsolidation(decay_exponent=0.97**10, noise_amplitude=0.0)
        np.testing.assert_allclose(weights[0], whole.apply([np.array([0.03, 0.4, -2.0])])[0])

    def test_the_length_of_the_sleep_does_not_change_its_strength(self) -> None:
        """The share of sleeping epochs is a schedule; the exponents 0 and 1 are the two limits."""
        weights = [np.array([[0.05, 3.0]])]
        seldom, always = (
            SleepConsolidation(noise_amplitude=0.0, duration_fraction=share).apply(weights)[0]
            for share in (0.1, 1.0)
        )
        np.testing.assert_array_equal(seldom, always)
        fixed = SleepConsolidation(decay_exponent=1.0, noise_amplitude=0.0).apply(weights)[0]
        np.testing.assert_allclose(fixed, weights[0])
        levelled = SleepConsolidation(decay_exponent=0.0, noise_amplitude=0.0).apply(weights)[0]
        np.testing.assert_allclose(levelled, [[0.2, 0.2]])

    def test_the_noise_has_the_amplitude_and_repeats_with_the_seed(self) -> None:
        """Weights at the target only get the noise; the arrays that came in stay as they were."""
        weights = [np.full((200, 200), 0.2)]
        sleep = SleepConsolidation(noise_amplitude=0.05)
        noise = sleep.apply(weights, seed=7)[0] - 0.2
        assert noise.std() == pytest.approx(0.05, rel=0.02)
        assert noise.mean() == pytest.approx(0.0, abs=1e-3)
        np.testing.assert_array_equal(sleep.apply(weights, seed=7)[0] - 0.2, noise)
        np.testing.assert_array_equal(weights[0], np.full((200, 200), 0.2))

    def test_should_sleep(self) -> None:
        """Sleep comes every ten epochs."""
        sleep = SleepConsolidation(duration_fraction=0.1)
        assert not sleep.should_sleep(0, 100)
        assert sleep.should_sleep(10, 100)
        assert sleep.should_sleep(20, 100)
        assert not sleep.should_sleep(5, 100)

    @pytest.mark.parametrize(
        "weights",
        [
            [],
            [np.array([[1.0, float("nan")]])],
            [np.array([[1.0, float("inf")]])],
            [[1.0, 2.0]],
        ],
    )
    def test_invalid_sleep_weights_fail_closed(self, weights: object) -> None:
        """Invalid weights are rejected."""
        sleep = SleepConsolidation()
        with pytest.raises(ValueError, match="weights"):
            sleep.apply(cast(list[npt.NDArray[np.float64]], weights))

    def test_empty_sleep_weight_matrix_fails_closed_before_reduction(self) -> None:
        """An empty weight matrix is rejected."""
        sleep = SleepConsolidation()

        with pytest.raises(ValueError, match="weights must contain non-empty arrays"):
            sleep.apply([np.array([], dtype=float)])

    @pytest.mark.parametrize("seed", [True, -1, 2**32])
    def test_invalid_sleep_seed_fails_closed_before_rng(self, seed: int) -> None:
        """A seed that is not an integer is rejected."""
        sleep = SleepConsolidation()

        with pytest.raises(ValueError, match="seed must be an integer in"):
            sleep.apply([np.ones((2, 2))], seed=seed)

    @pytest.mark.parametrize(
        ("epoch", "total_epochs"),
        [(-1, 10), (1, 0), (1, -10), (float("nan"), 10)],
    )
    def test_invalid_sleep_schedule_fails_closed(self, epoch: int, total_epochs: int) -> None:
        """An invalid sleep schedule is rejected."""
        sleep = SleepConsolidation()
        with pytest.raises(ValueError, match="epoch"):
            sleep.should_sleep(epoch, total_epochs)
