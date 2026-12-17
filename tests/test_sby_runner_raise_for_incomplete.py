# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRaiseForIncomplete from former test_sby_runner.py

"""Focused suite: TestRaiseForIncomplete from former test_sby_runner.py."""

from __future__ import annotations

import pytest
from sc_neurocore.compiler._sby_runner import (
    raise_for_incomplete,
    SbyRun,
)


class TestRaiseForIncomplete:
    """The verdict-completeness guard."""

    def test_pass_does_not_raise(self) -> None:
        """A PASS verdict does not raise."""
        raise_for_incomplete(SbyRun(verdict="PASS", rc=0, returncode=0), what="equivalence proof")

    def test_fail_does_not_raise(self) -> None:
        """A FAIL verdict does not raise."""
        raise_for_incomplete(SbyRun(verdict="FAIL", rc=2, returncode=2), what="property proof")

    def test_inconclusive_does_not_raise(self) -> None:
        """An inconclusive verdict does not raise."""
        # A base-case-passed / induction-inconclusive k-induction is a real outcome.
        raise_for_incomplete(SbyRun(verdict="UNKNOWN", rc=4, returncode=4), what="property proof")

    def test_inconclusive_raises_where_no_induction_was_asked(self) -> None:
        """A bounded caller refuses the inconclusive signature as a tool failure."""
        run = SbyRun(verdict="UNKNOWN", rc=4, returncode=4)
        with pytest.raises(RuntimeError, match="verdict=UNKNOWN, rc=4, returncode=4"):
            raise_for_incomplete(run, what="equivalence proof", inconclusive_allowed=False)

    def test_error_raises_with_label_and_tail(self) -> None:
        """An ERROR verdict raises with the label and log tail."""
        run = SbyRun(verdict="ERROR", rc=16, returncode=16, stdout="line1\nboom\n")
        with pytest.raises(RuntimeError, match="property proof did not complete"):
            raise_for_incomplete(run, what="property proof")

    def test_crash_without_done_line_raises(self) -> None:
        """A crash without a DONE line raises."""
        with pytest.raises(RuntimeError, match="verdict=UNKNOWN"):
            raise_for_incomplete(SbyRun(verdict="UNKNOWN", rc=-1, returncode=1), what="proof")

    @pytest.mark.parametrize(
        ("verdict", "rc", "returncode"),
        [
            ("PASS", 2, 2),
            ("FAIL", 0, 0),
            ("UNKNOWN", 0, 0),
            ("PASS", 0, -9),
            ("FAIL", 2, 0),
            ("UNKNOWN", 4, 0),
            ("PASS", 2, 0),
            ("FAIL", 0, 2),
        ],
    )
    def test_conflicting_status_raises(self, verdict: str, rc: int, returncode: int) -> None:
        """Reject disagreements even when the two numeric codes agree."""
        run = SbyRun(verdict=verdict, rc=rc, returncode=returncode)
        with pytest.raises(
            RuntimeError, match=rf"verdict={verdict}, rc={rc}, returncode={returncode}"
        ):
            raise_for_incomplete(run, what="proof")
