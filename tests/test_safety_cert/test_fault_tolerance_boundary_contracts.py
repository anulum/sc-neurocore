# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestBoundaryContracts from former test_fault_tolerance.py

"""Focused suite: TestBoundaryContracts from former test_fault_tolerance.py."""

from __future__ import annotations

import pytest
from sc_neurocore.safety_cert.safety_cert import (
    CCFAnalysis,
    HFTAssessment,
    HFTLevel,
    SILLevel,
)
from tests.test_safety_cert.fault_tolerance_support import (
    _unsafe,
)
from typing import (
    Any,
)


class TestBoundaryContracts:
    """Edge cases of the fault tolerance checks."""

    def test_common_cause_default_defence_contracts(self) -> None:
        """An analysis with its own list of defences is held to the same entries."""

        class OwnDefences(CCFAnalysis):
            """An analysis whose list holds a name instead of a defence."""

            DEFAULT_DEFENCES = [_unsafe("separation")]

        with pytest.raises(ValueError, match="DEFAULT_DEFENCES must contain CCFDefence entries"):
            OwnDefences()
        ccf = CCFAnalysis()
        ccf.defences[0].beta_reduction = _unsafe(float("nan"))
        with pytest.raises(ValueError, match="beta_reduction"):
            _ = ccf.beta_factor

    @pytest.mark.parametrize(
        ("sff", "target", "expected"),
        [
            (0.99, SILLevel.SIL_4, HFTLevel.HFT_1),
            (0.9, SILLevel.SIL_2, HFTLevel.HFT_0),
            (0.9, SILLevel.SIL_3, HFTLevel.HFT_1),
            (0.9, SILLevel.SIL_4, HFTLevel.HFT_2),
            (0.6, SILLevel.SIL_1, HFTLevel.HFT_0),
            (0.6, SILLevel.SIL_2, HFTLevel.HFT_1),
            (0.6, SILLevel.SIL_3, HFTLevel.HFT_2),
            (0.6, SILLevel.SIL_4, None),
            (0.59, SILLevel.SIL_1, HFTLevel.HFT_1),
            (0.59, SILLevel.SIL_2, HFTLevel.HFT_2),
            (0.59, SILLevel.SIL_3, None),
        ],
    )
    def test_hft_threshold_boundaries(self, sff: Any, target: Any, expected: Any) -> None:
        """Each SFF threshold gives its fault tolerance."""
        assert HFTAssessment(sff=sff, target_sil=target).required_hft == expected
