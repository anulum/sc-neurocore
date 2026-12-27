# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFaultResilienceSuite from former test_resilience.py

"""What each fault does to the weights, and what the suite reports of it."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.resilience import FaultModel, FaultResilienceSuite, FaultType

Matrix = np.ndarray[Any, Any]


def mean_size(weights: list[Matrix]) -> float:
    """Stand for an accuracy: the mean absolute weight of all layers, at most one."""
    return float(np.clip(np.mean([np.abs(w).mean() for w in weights]), 0, 1))


@pytest.fixture()
def suite() -> FaultResilienceSuite:
    """Return a suite with two layers of normal weights."""
    rng = np.random.default_rng(0)
    return FaultResilienceSuite(
        eval_fn=mean_size, weights=[rng.normal(0, 0.5, (80, 40)), rng.normal(0, 0.1, (20, 80))]
    )


class TestInjectFault:
    """The damage in the matrices."""

    @pytest.mark.parametrize("fault_type", [FaultType.STUCK_AT_ZERO, FaultType.DEAD_SYNAPSE])
    def test_a_share_of_the_weights_reads_zero(
        self, suite: FaultResilienceSuite, fault_type: FaultType
    ) -> None:
        """Half of the weights become 0 and the others stay, whichever of the two names is used."""
        faulted = suite.inject_fault(FaultModel(fault_type, rate=0.5))
        for before, after in zip(suite.weights, faulted, strict=True):
            zero = after == 0
            assert 0.4 < zero.mean() < 0.6
            np.testing.assert_array_equal(after[~zero], before[~zero])

    def test_a_weight_stuck_at_one_reads_the_largest_number_of_its_layer(
        self, suite: FaultResilienceSuite
    ) -> None:
        """Without a given range each layer has its own largest number."""
        faulted = suite.inject_fault(FaultModel(FaultType.STUCK_AT_ONE, rate=0.5))
        for before, after in zip(suite.weights, faulted, strict=True):
            changed = after != before
            assert 0.4 < changed.mean() < 0.6
            np.testing.assert_array_equal(after[changed], np.abs(before).max())

    def test_the_range_of_the_memory_can_be_given(self) -> None:
        """Streams that stick at one stand for the probability 1, however small the weights are."""
        suite = FaultResilienceSuite(mean_size, [np.full((4, 4), 0.2)], largest=1.0)
        faulted = suite.inject_fault(FaultModel(FaultType.STUCK_AT_ONE, rate=1.0))
        np.testing.assert_array_equal(faulted[0], np.ones((4, 4)))

    @pytest.mark.parametrize("bits", [2, 4, 8, 16, 32])
    def test_a_bit_flip_changes_exactly_one_bit_of_the_stored_number(self, bits: int) -> None:
        """Codes before and after differ in one bit, and every bit has its turn."""
        top = 2 ** (bits - 1) - 1
        codes = np.random.default_rng(1).integers(-top, top, size=(60, 60), endpoint=True)
        codes[0, 0] = top
        suite = FaultResilienceSuite(mean_size, [codes / top], bits=bits)
        after = suite.inject_fault(FaultModel(FaultType.WEIGHT_BIT_FLIP, rate=1.0))[0]
        read = np.rint(after * top).astype(np.int64)
        np.testing.assert_allclose(after * top, read, atol=1e-6)
        assert read.min() >= -top - 1
        assert read.max() <= top
        flipped = (codes ^ read) & (2**bits - 1)
        assert set(flipped.ravel().tolist()) == {1 << bit for bit in range(bits)}

    def test_a_weight_beyond_the_range_is_stored_as_the_largest_number(self) -> None:
        """A flip starts from the stored number, which the memory has cut."""
        suite = FaultResilienceSuite(mean_size, [np.full((50, 50), 5.0)], bits=4, largest=0.7)
        after = suite.inject_fault(FaultModel(FaultType.WEIGHT_BIT_FLIP, rate=1.0))[0]
        # 7 is 0111: without one of its bits it is 6, 5 or 3, and with the sign bit it is -1.
        assert set(np.rint(after * 10).astype(int).ravel().tolist()) == {6, 5, 3, -1}

    @pytest.mark.parametrize(("strength", "size"), [(None, 0.25), (2.0, 2.0)])
    def test_noise_has_the_given_size(
        self, suite: FaultResilienceSuite, strength: float | None, size: float
    ) -> None:
        """A quarter of the weights gets noise, by itself of the size of the rate."""
        fault = FaultModel(FaultType.NOISY_MEMBRANE, rate=0.25, strength=strength)
        change = suite.inject_fault(fault)[0] - suite.weights[0]
        assert np.count_nonzero(change) / change.size == pytest.approx(0.25, abs=0.03)
        spread = change[change != 0].std() / suite.weights[0].std()
        assert spread == pytest.approx(size, rel=0.1)

    @pytest.mark.parametrize(("strength", "part"), [(None, 0.3), (0.5, 0.5), (4.0, 1.0)])
    def test_a_biased_stream_moves_towards_a_half(
        self, strength: float | None, part: float
    ) -> None:
        """The way to 0.5 is the strength or the rate, and never longer than the whole way."""
        weights = np.random.default_rng(3).random((40, 40))
        suite = FaultResilienceSuite(mean_size, [weights])
        fault = FaultModel(FaultType.BITSTREAM_BIAS, rate=0.3, strength=strength)
        after = suite.inject_fault(fault)[0]
        changed = after != weights
        assert 0.2 < changed.mean() < 0.4
        np.testing.assert_allclose(
            after[changed], weights[changed] + part * (0.5 - weights[changed])
        )

    @pytest.mark.parametrize("fault_type", list(FaultType))
    def test_the_other_layer_and_the_weights_of_the_suite_stay(
        self, suite: FaultResilienceSuite, fault_type: FaultType
    ) -> None:
        """A fault in one layer reaches neither the other nor the undamaged copy."""
        before = [w.copy() for w in suite.weights]
        faulted = suite.inject_fault(FaultModel(fault_type, rate=0.9, layer_index=1))
        np.testing.assert_array_equal(faulted[0], before[0])
        assert not np.array_equal(faulted[1], before[1])
        for kept, original in zip(suite.weights, before, strict=True):
            np.testing.assert_array_equal(kept, original)

    @pytest.mark.parametrize("fault_type", list(FaultType))
    def test_integer_weights_take_every_fault(self, fault_type: FaultType) -> None:
        """Weights stored as integers are damaged without cutting the result to an integer."""
        weights = np.random.default_rng(4).integers(-127, 127, size=(30, 30), dtype=np.int8)
        suite = FaultResilienceSuite(mean_size, [weights])
        after = suite.inject_fault(FaultModel(fault_type, rate=0.5, strength=0.25))[0]
        assert after.dtype == np.float64
        assert np.any(after != weights)
        if fault_type == FaultType.BITSTREAM_BIAS:
            changed = after != weights
            np.testing.assert_allclose(after[changed], weights[changed] * 0.75 + 0.125)

    @pytest.mark.parametrize("fault_type", list(FaultType))
    def test_a_silent_matrix_can_be_damaged(self, fault_type: FaultType) -> None:
        """Weights of zero have no range of their own, so the memory holds numbers up to one."""
        suite = FaultResilienceSuite(mean_size, [np.zeros((20, 20))])
        after = suite.inject_fault(FaultModel(fault_type, rate=1.0))[0]
        assert np.all(np.isfinite(after))
        if fault_type == FaultType.STUCK_AT_ONE:
            np.testing.assert_array_equal(after, 1.0)


class TestExperiments:
    """Accuracy before and after, sweeps and the audit."""

    def test_a_run_reports_both_accuracies(self, suite: FaultResilienceSuite) -> None:
        """The loss is the difference, and the result names its seed."""
        result = suite.run_single(FaultModel(FaultType.STUCK_AT_ZERO, rate=0.5, seed=7))
        assert result.accuracy_before == suite.baseline_accuracy > result.accuracy_after
        assert result.degradation == result.accuracy_before - result.accuracy_after
        assert result.seed == 7

    def test_the_network_without_damage_is_tested_once(self) -> None:
        """Ten experiments ask eleven times for an accuracy."""
        asked: list[int] = []

        def accuracy(weights: list[Matrix]) -> float:
            asked.append(len(weights))
            return mean_size(weights)

        suite = FaultResilienceSuite(accuracy, [np.ones((3, 3))])
        suite.sweep(FaultType.STUCK_AT_ZERO, seeds=(1, 2))
        assert len(asked) == 11

    def test_sweep_without_rates_uses_the_default_rates(self, suite: FaultResilienceSuite) -> None:
        """Without explicit rates, the sweep tests faults at 1, 5, 10, 20 and 50 percent."""
        report = suite.sweep(FaultType.STUCK_AT_ZERO)
        assert [r.fault_rate for r in report.results] == [0.01, 0.05, 0.1, 0.2, 0.5]
        assert {r.layer_index for r in report.results} == {None}

    def test_the_curve_is_the_mean_over_layers_and_seeds(self, suite: FaultResilienceSuite) -> None:
        """A sweep over two layers and three seeds gives one point for each rate."""
        report = suite.sweep(
            FaultType.DEAD_SYNAPSE, rates=[0.5, 0.1], per_layer=True, seeds=range(3)
        )
        assert len(report.results) == 2 * 2 * 3
        assert {(r.layer_index, r.seed) for r in report.results} == {
            (layer, seed) for layer in (0, 1) for seed in range(3)
        }
        curve = report.degradation_curve(FaultType.DEAD_SYNAPSE)
        assert [rate for rate, _ in curve] == [0.1, 0.5]
        for rate, lost in curve:
            assert lost == pytest.approx(
                np.mean([r.degradation for r in report.results if r.fault_rate == rate])
            )
        assert report.degradation_curve(FaultType.STUCK_AT_ONE) == []

    def test_the_layer_that_loses_most_is_named(self, suite: FaultResilienceSuite) -> None:
        """The first layer has the larger weights and so the larger loss."""
        report = suite.sweep(FaultType.STUCK_AT_ZERO, rates=[0.5], per_layer=True)
        assert report.most_vulnerable_layer() == 0

    def test_full_audit(self, suite: FaultResilienceSuite) -> None:
        """The audit covers every fault, layer, rate and seed."""
        report = suite.full_audit(seeds=(1, 2))
        assert len(report.results) == len(FaultType) * 2 * 4 * 2
        assert {r.fault_type for r in report.results} == set(FaultType)
        assert "Fault Resilience Report: 96 experiments" in report.summary()


class TestRefusals:
    """Descriptions of no memory and of no fault."""

    @pytest.mark.parametrize("bits", [1, 0, 33])
    def test_a_width_out_of_range(self, bits: int) -> None:
        """A signed number needs two bits at least."""
        with pytest.raises(ValueError, match="bits must lie between 2 and 32"):
            FaultResilienceSuite(mean_size, [np.ones((2, 2))], bits=bits)

    @pytest.mark.parametrize("largest", [0.0, -1.0, float("inf"), float("nan")])
    def test_a_largest_number_that_is_none(self, largest: float) -> None:
        """The largest number is positive and finite."""
        with pytest.raises(ValueError, match="largest must be positive and finite"):
            FaultResilienceSuite(mean_size, [np.ones((2, 2))], largest=largest)

    @pytest.mark.parametrize("rate", [-0.1, 1.5, float("nan")])
    def test_a_rate_that_is_no_chance(self, rate: float) -> None:
        """Ten percent is 0.1, not 10."""
        with pytest.raises(ValueError, match="rate must lie between 0 and 1"):
            FaultModel(FaultType.STUCK_AT_ZERO, rate=rate)

    @pytest.mark.parametrize("strength", [-1.0, float("inf"), float("nan")])
    def test_a_strength_that_is_no_size(self, strength: float) -> None:
        """A strength is finite and not negative."""
        with pytest.raises(ValueError, match="strength must be finite and not negative"):
            FaultModel(FaultType.NOISY_MEMBRANE, rate=0.1, strength=strength)
