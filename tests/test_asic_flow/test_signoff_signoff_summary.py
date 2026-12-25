# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestSignoffSummary from former test_signoff.py

"""Focused suite: TestSignoffSummary from former test_signoff.py."""

from __future__ import annotations

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DRCViolation,
    SignoffCheckResult,
    SignoffSummary,
)


class TestSignoffSummary:
    """The overall signoff summary."""

    def test_all_pass(self) -> None:
        """Every passing check gives an overall pass."""
        s = SignoffSummary(
            timing=SignoffCheckResult("STA", True, ""),
            power=SignoffCheckResult("Power", True, ""),
            area=SignoffCheckResult("Area", True, ""),
            lvs_match=True,
            drc=SignoffCheckResult("DRC", True, ""),
        )
        assert s.all_pass

    @pytest.mark.parametrize("drc", [None, SignoffCheckResult("DRC", False, "not readable")])
    def test_design_rules_that_nobody_checked(self, drc: SignoffCheckResult | None) -> None:
        """An empty list of violations is no clean result."""
        s = SignoffSummary(
            timing=SignoffCheckResult("STA", True, ""),
            power=SignoffCheckResult("Power", True, ""),
            area=SignoffCheckResult("Area", True, ""),
            lvs_match=True,
            drc=drc,
        )
        assert not s.drc_clean
        assert not s.all_pass

    def test_warnings_alone_do_not_fail(self) -> None:
        """Only an error with a count above zero makes the masks unclean."""
        s = SignoffSummary(
            timing=SignoffCheckResult("STA", True, ""),
            power=SignoffCheckResult("Power", True, ""),
            area=SignoffCheckResult("Area", True, ""),
            drc_violations=[DRCViolation("density", 2, "warning"), DRCViolation("m1.1", 0)],
            lvs_match=True,
            drc=SignoffCheckResult("DRC", True, ""),
        )
        assert s.drc_clean and s.all_pass

    def test_drc_failure(self) -> None:
        """A DRC failure fails the whole signoff."""
        s = SignoffSummary(
            timing=SignoffCheckResult("STA", True, ""),
            power=SignoffCheckResult("Power", True, ""),
            area=SignoffCheckResult("Area", True, ""),
            drc_violations=[DRCViolation("min_width", 5, "error")],
            lvs_match=True,
            drc=SignoffCheckResult("DRC", True, ""),
        )
        assert not s.drc_clean
        assert not s.all_pass

    def test_to_dict(self) -> None:
        """The summary dictionary names timing and the overall result."""
        s = SignoffSummary(
            timing=SignoffCheckResult("STA", True, "ok"),
            power=SignoffCheckResult("Power", True, "ok"),
            area=SignoffCheckResult("Area", True, "ok"),
        )
        d = s.to_dict()
        assert "timing" in d
        assert "all_pass" in d
