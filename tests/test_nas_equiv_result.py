# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestEquivResult from former test_nas.py

"""Focused suite: TestEquivResult from former test_nas.py."""

from __future__ import annotations

import pytest
from sc_neurocore.nas.equiv import (
    EQUIV_STATUSES,
    EquivResult,
)


class TestEquivResult:
    """Equivalence results."""

    def test_summary_pass(self) -> None:
        """A proved result reads as proved."""
        r = EquivResult(
            module="sc_lif_neuron", passed=True, depth=30, engine="z3", log="ok", status="PROVED"
        )
        assert "PROVED" in r.summary()

    @pytest.mark.parametrize("status", [s for s in EQUIV_STATUSES if s != "PROVED"])
    def test_summary_names_every_other_status(self, status: str) -> None:
        """Every status other than PROVED does not pass and is named by the summary."""
        r = EquivResult(
            module="sc_lif_neuron", passed=False, depth=30, engine="z3", log="", status=status
        )
        assert f": {status} (" in r.summary()

    def test_an_unknown_status_is_refused(self) -> None:
        """Only the six statuses are accepted."""
        with pytest.raises(ValueError, match="unknown equivalence status"):
            EquivResult(module="m", passed=False, depth=1, engine="z3", log="", status="FAILED")

    @pytest.mark.parametrize(("passed", "status"), [(True, "NOT_RUN"), (False, "PROVED")])
    def test_a_flag_that_contradicts_the_status_is_refused(self, passed: bool, status: str) -> None:
        """The passed flag is True exactly when the status is PROVED."""
        with pytest.raises(ValueError, match="exactly when the status is PROVED"):
            EquivResult(module="m", passed=passed, depth=1, engine="z3", log="", status=status)
