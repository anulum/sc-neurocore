# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFaultResilienceSuite from former test_resilience.py

"""Focused suite: TestFaultResilienceSuite from former test_resilience.py."""

from __future__ import annotations

import numpy as np
from sc_neurocore.resilience import (
    FaultModel,
    FaultResilienceSuite,
)
from sc_neurocore.resilience.fault_suite import (
    FaultType,
)
from tests.resilience_support import (
    _eval_fn,
)


class TestFaultResilienceSuite:
    """The fault resilience audit suite."""

    def _make_suite(self) -> FaultResilienceSuite:
        weights = [np.random.randn(8, 4) * 0.5, np.random.randn(2, 8) * 0.5]
        return FaultResilienceSuite(eval_fn=_eval_fn, weights=weights)

    def test_baseline(self) -> None:
        """The fault-free accuracy is positive."""
        suite = self._make_suite()
        assert suite.baseline_accuracy > 0

    def test_inject_stuck_at_zero(self) -> None:
        """Stuck-at-zero faults zero a share of the weights."""
        suite = self._make_suite()
        fault = FaultModel(FaultType.STUCK_AT_ZERO, rate=0.5, seed=42)
        faulted = suite.inject_fault(fault)
        zero_frac = np.mean(faulted[0] == 0)
        assert zero_frac > 0.3

    def test_inject_stuck_at_one(self) -> None:
        """Stuck-at-one faults set some weights to one."""
        suite = self._make_suite()
        fault = FaultModel(FaultType.STUCK_AT_ONE, rate=0.5, seed=42)
        faulted = suite.inject_fault(fault)
        assert np.any(faulted[0] == 1.0)

    def test_inject_bit_flip(self) -> None:
        """Bit flips change the weights."""
        suite = self._make_suite()
        fault = FaultModel(FaultType.WEIGHT_BIT_FLIP, rate=0.5, seed=42)
        faulted = suite.inject_fault(fault)
        assert not np.array_equal(faulted[0], suite.weights[0])

    def test_inject_per_layer(self) -> None:
        """Faults on one layer leave the other unchanged."""
        suite = self._make_suite()
        fault = FaultModel(FaultType.DEAD_SYNAPSE, rate=0.9, layer_index=0, seed=42)
        faulted = suite.inject_fault(fault)
        assert np.mean(faulted[0] == 0) > 0.5
        np.testing.assert_array_equal(faulted[1], suite.weights[1])

    def test_inject_noisy_membrane(self) -> None:
        """Membrane noise changes the weights."""
        suite = self._make_suite()
        fault = FaultModel(FaultType.NOISY_MEMBRANE, rate=0.1, seed=42)
        faulted = suite.inject_fault(fault)
        assert not np.array_equal(faulted[0], suite.weights[0])

    def test_inject_bitstream_bias(self) -> None:
        """Bitstream bias changes the weights."""
        suite = self._make_suite()
        fault = FaultModel(FaultType.BITSTREAM_BIAS, rate=0.3, seed=42)
        faulted = suite.inject_fault(fault)
        assert not np.array_equal(faulted[0], suite.weights[0])

    def test_run_single(self) -> None:
        """A single fault run does not raise the accuracy."""
        suite = self._make_suite()
        fault = FaultModel(FaultType.STUCK_AT_ZERO, rate=0.1)
        result = suite.run_single(fault)
        assert result.accuracy_before >= result.accuracy_after
        assert result.degradation >= 0

    def test_sweep(self) -> None:
        """A rate sweep gives one result per rate."""
        suite = self._make_suite()
        report = suite.sweep(FaultType.STUCK_AT_ZERO, rates=[0.01, 0.1, 0.5])
        assert len(report.results) == 3
        curve = report.degradation_curve(FaultType.STUCK_AT_ZERO)
        assert len(curve) == 3

    def test_sweep_per_layer(self) -> None:
        """A per-layer sweep gives one result per layer and rate."""
        suite = self._make_suite()
        report = suite.sweep(FaultType.DEAD_SYNAPSE, rates=[0.1, 0.5], per_layer=True)
        assert len(report.results) == 4

    def test_full_audit(self) -> None:
        """The full audit covers every fault type, layer and rate."""
        suite = self._make_suite()
        report = suite.full_audit()
        assert len(report.results) == len(FaultType) * 2 * 4
        s = report.summary()
        assert "Fault Resilience" in s

    def test_most_vulnerable_layer(self) -> None:
        """The most vulnerable layer is one of the two layers."""
        suite = self._make_suite()
        report = suite.sweep(FaultType.STUCK_AT_ZERO, rates=[0.5], per_layer=True)
        mvl = report.most_vulnerable_layer()
        assert mvl in [0, 1]

    def test_sweep_without_rates_uses_the_default_rates(self) -> None:
        """Without explicit rates, the sweep tests faults at 1, 5, 10, 20 and 50 percent."""
        report = self._make_suite().sweep(FaultType.STUCK_AT_ZERO)
        assert [r.fault_rate for r in report.results] == [0.01, 0.05, 0.1, 0.2, 0.5]
