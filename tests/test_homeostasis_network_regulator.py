# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the regulation of thresholds and learning rate

"""Thresholds and a learning rate that follow the firing rates of a population."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
from sc_neurocore.homeostasis import (
    NetworkRegulator,
    StabilityMetrics,
)


class TestNetworkRegulator:
    """Homeostatic regulation of a network."""

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("target_rate", -0.1),
            ("target_rate", float("nan")),
            ("target_rate", True),
            ("rate_tolerance", -0.1),
            ("rate_tolerance", 1.1),
            ("rate_tolerance", True),
            ("threshold_step", -0.01),
            ("threshold_step", True),
            ("lr_scale_factor", 0.0),
            ("lr_scale_factor", 1.1),
            ("lr_scale_factor", float("inf")),
            ("lr_scale_factor", True),
            ("min_threshold", float("nan")),
            ("min_threshold", True),
            ("max_spread", -0.1),
            ("max_spread", float("inf")),
        ],
    )
    def test_invalid_regulator_parameters_fail_closed(self, field: str, value: float) -> None:
        """Each invalid regulator parameter is rejected."""
        kwargs: dict[str, float] = {
            "target_rate": 0.1,
            "rate_tolerance": 0.5,
            "threshold_step": 0.01,
            "lr_scale_factor": 0.95,
        }
        kwargs[field] = value
        with pytest.raises(ValueError, match=field):
            NetworkRegulator(**kwargs)

    def test_stable(self) -> None:
        """A stable network keeps its thresholds."""
        reg = NetworkRegulator(target_rate=0.1)
        rates = np.full(20, 0.1)
        thresholds = np.ones(20)
        new_th, new_lr, m = reg.regulate(rates, thresholds, 0.01)
        assert m.is_stable
        np.testing.assert_array_equal(new_th, thresholds)

    def test_too_active(self) -> None:
        """An over-active network raises its thresholds."""
        reg = NetworkRegulator(target_rate=0.1, rate_tolerance=0.5)
        rates = np.full(20, 0.5)
        thresholds = np.ones(20)
        new_th, _, m = reg.regulate(rates, thresholds, 0.01)
        assert not m.is_stable
        assert (new_th > thresholds).all()

    def test_too_quiet(self) -> None:
        """A quiet network lowers its thresholds."""
        reg = NetworkRegulator(target_rate=0.1, rate_tolerance=0.5)
        rates = np.full(20, 0.01)
        thresholds = np.ones(20)
        new_th, _, m = reg.regulate(rates, thresholds, 0.01)
        assert (new_th < thresholds).all()

    @pytest.mark.parametrize("target", [0.02, 0.1, 0.3, 0.5])
    @pytest.mark.parametrize(("busy", "scaled"), [(19, True), (21, False), (100, False)])
    def test_the_learning_rate_falls_when_few_neurons_do_all_the_work(
        self, target: float, busy: int, scaled: bool
    ) -> None:
        """Below a fifth of busy neurons the deviation exceeds twice the mean, for every target."""
        rates = np.zeros(100)
        rates[:busy] = target * 100 / busy
        _, rate, metrics = NetworkRegulator(target_rate=target).regulate(rates, np.ones(100), 0.01)
        assert rate == pytest.approx(0.0095 if scaled else 0.01)
        assert metrics.is_stable
        assert metrics.adjustments_made == (["lr *0.95"] if scaled else [])

    def test_the_spread_that_is_allowed_can_be_chosen(self) -> None:
        """Rates of 0.1 and 0.3 deviate by half of their mean."""
        rates = np.array([0.1, 0.3])
        for spread, expected in ((0.6, 1.0), (0.4, 0.5)):
            regulator = NetworkRegulator(0.2, lr_scale_factor=0.5, max_spread=spread)
            assert regulator.regulate(rates, np.ones(2), 1.0)[1] == expected

    def test_a_silent_population_has_no_spread(self) -> None:
        """Nobody fires, so nobody fires more than the others."""
        assert NetworkRegulator().regulate(np.zeros(5), np.ones(5), 0.01)[1] == 0.01

    def test_thresholds_of_a_silent_population_stop_above_zero(self) -> None:
        """They fall by a step in each call and stay at the lowest value from then on."""
        regulator = NetworkRegulator(threshold_step=0.3)
        thresholds, silent = np.array([1.0, 0.5]), np.zeros(2)
        for expected in ([0.7, 0.2], [0.4, 0.01], [0.1, 0.01], [0.01, 0.01]):
            thresholds, _, metrics = regulator.regulate(silent, thresholds, 0.0)
            np.testing.assert_allclose(thresholds, expected)
            assert metrics.adjustments_made == ["thresholds -0.300"]
        thresholds, _, metrics = regulator.regulate(silent, thresholds, 0.0)
        np.testing.assert_allclose(thresholds, [0.01, 0.01])
        assert metrics.adjustments_made == ["thresholds at their lowest"]
        assert not metrics.is_stable

    def test_thresholds_in_millivolts_need_a_lowest_value(self) -> None:
        """The default would lift -50 mV to 0; the message names the parameter to set."""
        thresholds, silent = np.full(3, -50.0), np.zeros(3)
        with pytest.raises(ValueError, match="go down to -50, below min_threshold 0.01"):
            NetworkRegulator(threshold_step=0.5).regulate(silent, thresholds, 0.0)
        regulator = NetworkRegulator(threshold_step=0.5, min_threshold=-60.0)
        lowered, _, _ = regulator.regulate(silent, thresholds, 0.0)
        np.testing.assert_array_equal(lowered, [-50.5] * 3)

    def test_thresholds_of_whole_numbers_can_be_moved(self) -> None:
        """The step is a fraction, so the new thresholds are floating-point numbers."""
        raised, _, _ = NetworkRegulator().regulate(np.full(2, 0.9), np.ones(2, dtype=int), 0.0)
        np.testing.assert_allclose(raised, [1.01, 1.01])

    def test_with_weights(self) -> None:
        """Weights give a positive weight norm."""
        reg = NetworkRegulator(target_rate=0.1)
        rates = np.full(10, 0.1)
        thresholds = np.ones(10)
        weights = [np.random.randn(10, 10)]
        _, _, m = reg.regulate(rates, thresholds, 0.01, weights=weights)
        assert m.weight_norm > 0

    @pytest.mark.parametrize(
        ("weights", "ratio", "text"),
        [
            ([np.array([[3.0, -1.0]]), np.array([1.0, -1.0, 0.0])], 2.0, "E/I ratio: 2.00"),
            ([np.array([0.5, 0.0])], np.inf, "E/I ratio: inf"),
            ([np.zeros(3)], np.nan, "E/I ratio: not measured"),
            (None, np.nan, "E/I ratio: not measured"),
        ],
    )
    def test_the_report_holds_the_ratio_of_excitation_and_inhibition(
        self, weights: list[npt.NDArray[np.float64]] | None, ratio: float, text: str
    ) -> None:
        """Both sums run over all arrays; what was not measured is not given as balanced."""
        reg = NetworkRegulator(target_rate=0.1)
        _, _, metrics = reg.regulate(np.full(2, 0.1), np.ones(2), 0.01, weights=weights)
        np.testing.assert_equal(metrics.ei_ratio, ratio)
        assert text in metrics.summary()

    @pytest.mark.parametrize(
        ("rates", "thresholds", "learning_rate"),
        [
            (np.array([0.1, float("nan")]), np.ones(2), 0.01),
            (np.array([[0.1, 0.1]]), np.ones(2), 0.01),
            (np.array([0.1, 0.1]), np.ones((2, 1)), 0.01),
            (np.array([0.1, 0.1]), np.ones(3), 0.01),
            (np.array([0.1, 0.1]), np.ones(2), -0.01),
            (np.array([0.1, 0.1]), np.ones(2), float("inf")),
            (np.array([0.1, 0.1]), np.ones(2), True),
            (np.array([], dtype=float), np.array([], dtype=float), 0.01),
            (np.array([0.1, -0.1]), np.ones(2), 0.01),
            (np.array([True, False]), np.ones(2), 0.01),
            (np.array(["0.1", "0.2"], dtype=object), np.ones(2), 0.01),
        ],
    )
    def test_invalid_regulation_inputs_fail_closed(
        self,
        rates: npt.NDArray[np.float64],
        thresholds: npt.NDArray[np.float64],
        learning_rate: float,
    ) -> None:
        """Invalid regulation inputs are rejected."""
        reg = NetworkRegulator(target_rate=0.1)
        with pytest.raises(ValueError, match="regulate"):
            reg.regulate(rates, thresholds, learning_rate)

    def test_invalid_weight_matrix_fails_closed(self) -> None:
        """An invalid weight matrix is rejected."""
        reg = NetworkRegulator(target_rate=0.1)
        rates = np.full(2, 0.1)
        thresholds = np.ones(2)
        with pytest.raises(ValueError, match="weights"):
            reg.regulate(rates, thresholds, 0.01, weights=[np.array([[1.0, float("nan")]])])

    def test_summary(self) -> None:
        """A stable network is summarised as stable."""
        m = StabilityMetrics(mean_firing_rate=0.15, is_stable=True)
        s = m.summary()
        assert "STABLE" in s

    def test_summary_lists_adjustments(self) -> None:
        """An unstable summary lists its adjustments."""
        m = StabilityMetrics(mean_firing_rate=0.25, is_stable=False, adjustments_made=["lr *0.95"])

        summary = m.summary()

        assert "UNSTABLE" in summary
        assert "Adjustments: lr *0.95" in summary
