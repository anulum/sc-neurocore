# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestBoundaryContracts from former test_failure_analysis.py

"""Focused suite: TestBoundaryContracts from former test_failure_analysis.py."""

from __future__ import annotations

import math

import pytest
from sc_neurocore.safety_cert.safety_cert import (
    FailureCategory,
    FailureMode,
    FMEDA,
    ReliabilityMetrics,
    SILLevel,
)
from typing import (
    Any,
)


class TestBoundaryContracts:
    """Edge cases of the failure analysis."""

    def test_fmeda_rejects_nonfinite_aggregate_total(self) -> None:
        """A non-finite total failure rate is rejected."""
        fmeda = FMEDA()
        fmeda.add_failure_mode(FailureMode("F1", "core", "desc", FailureCategory.SAFE, 1e308, 1.0))
        fmeda.add_failure_mode(FailureMode("F2", "core", "desc", FailureCategory.SAFE, 1e308, 1.0))
        with pytest.raises(ValueError, match="total_failure_rate"):
            _ = fmeda.total_failure_rate

    def test_fmeda_empty_and_zero_rate_paths_are_bounded(self) -> None:
        """Empty and zero-rate analyses have an SFF of 0."""
        empty = FMEDA()
        assert empty.safe_failure_fraction == 0.0
        zero = FMEDA()
        zero.add_failure_mode(FailureMode("F1", "core", "desc", FailureCategory.SAFE, 0.0, 1.0))
        assert zero.safe_failure_fraction == 0.0
        detected_zero = FMEDA()
        detected_zero.add_failure_mode(
            FailureMode("F2", "core", "desc", FailureCategory.DANGEROUS_DETECTED, 0.0, 0.9)
        )
        with pytest.raises(ValueError, match="denominator"):
            _ = detected_zero.diagnostic_coverage

    def test_fmeda_component_sff_rejects_nonfinite_component_total(self) -> None:
        """A non-finite component total is rejected."""
        fmeda = FMEDA()
        fmeda.add_failure_mode(FailureMode("F1", "core", "desc", FailureCategory.SAFE, 1e308, 1.0))
        fmeda.add_failure_mode(FailureMode("F2", "core", "desc", FailureCategory.SAFE, 1e308, 1.0))
        with pytest.raises(ValueError, match="component failure-rate totals"):
            fmeda.sff_by_component()

    def test_fmeda_sil_threshold_boundaries(self) -> None:
        """The SFF thresholds give SIL 4 and SIL 3."""
        sil4 = FMEDA()
        sil4.add_failure_mode(
            FailureMode("F1", "core", "desc", FailureCategory.DANGEROUS_DETECTED, 1.0, 0.99)
        )
        assert sil4.max_achievable_sil() == SILLevel.SIL_4
        sil3 = FMEDA()
        sil3.add_failure_mode(
            FailureMode("F2", "core", "desc", FailureCategory.DANGEROUS_DETECTED, 1.0, 0.99)
        )
        sil3.add_failure_mode(
            FailureMode("F3", "core", "desc", FailureCategory.DANGEROUS_UNDETECTED, 0.0102, 0.0)
        )
        assert sil3.max_achievable_sil() == SILLevel.SIL_3
        none = FMEDA()
        none.add_failure_mode(
            FailureMode("F4", "core", "desc", FailureCategory.DANGEROUS_UNDETECTED, 1.0, 0.0)
        )
        assert none.max_achievable_sil() is None
        assert "Max achievable SIL: none" in none.generate_report()
        none.add_failure_mode(FailureMode("F5", "core", "desc", FailureCategory.SAFE, 1.5))
        assert none.max_achievable_sil() == SILLevel.SIL_1

    def test_a_failure_mode_with_its_own_share_is_held_to_the_range(self) -> None:
        """A kind of failure mode that works out its safe share itself cannot bring in a non-number."""

        class MeasuredMode(FailureMode):
            """A failure mode whose safe share comes from a measurement without a sample."""

            @property
            def safe_failure_fraction(self) -> float:
                """Return the share, which no sample supports."""
                return math.nan

        analysis = FMEDA()
        analysis.add_failure_mode(MeasuredMode("F1", "core", "desc", FailureCategory.SAFE, 1.0))
        with pytest.raises(ValueError, match="safe_failure_fraction must be a finite value"):
            analysis.max_achievable_sil()

    @pytest.mark.parametrize(
        ("dangerous_undetected_fit", "expected"),
        [
            (9.9, SILLevel.SIL_4),
            (10.0, SILLevel.SIL_3),
            (100.0, SILLevel.SIL_2),
            (1000.0, SILLevel.SIL_1),
            (9999.0, SILLevel.SIL_1),
            (10000.0, None),
        ],
    )
    def test_reliability_pfh_sil_thresholds(
        self, dangerous_undetected_fit: Any, expected: Any
    ) -> None:
        """Each PFH threshold gives its SIL."""
        metrics = ReliabilityMetrics(
            total_fit=dangerous_undetected_fit, dangerous_undetected_fit=dangerous_undetected_fit
        )
        assert metrics.pfh_sil == expected
