# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Judge of the signoff reports

"""Judge the reports of the signoff tools, and read what the scripts ask of them."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.asic_flow.asic_flow import (
    DesignParams,
    DRCViolation,
    PDKConfig,
    PDKType,
    SignoffGenerator,
)


class TestSignoffGenerator:
    """Signoff scripts and pass or fail decisions."""

    def test_sta_script(self) -> None:
        """The STA script reports checks and total negative slack."""
        pdk = PDKConfig.from_pdk_type(PDKType.SKY130)
        design = DesignParams()
        script = SignoffGenerator.generate_sta_script(pdk, design)
        assert "report_checks" in script
        assert "report_tns" in script

    @pytest.mark.parametrize(
        ("report", "passed", "details"),
        [
            (
                "rules_checked 239\nrules_broken 0\nviolations 0\nleft_out antennas\n",
                True,
                "rules_checked=239 rules_broken=0 violations=0",
            ),
            (
                "rules_checked 239\nrules_broken 1\nviolations 2\nviolation m1.1 2\n",
                False,
                "rules_checked=239 rules_broken=1 violations=2",
            ),
            (
                "rules_checked 0\nrules_broken 0\nviolations 0\n",
                False,
                "rules_checked=0 rules_broken=0 violations=0",
            ),
            (
                "rules_checked 239\nrules_broken 0\nviolations 2\n",
                False,
                "rules_checked=239 rules_broken=0 violations=2",
            ),
            (
                "rules_checked 239\nrules_broken 1\nviolations 0\n",
                False,
                "rules_checked=239 rules_broken=1 violations=0",
            ),
        ],
    )
    def test_the_report_of_the_design_rules_is_judged(
        self, report: str, passed: bool, details: str
    ) -> None:
        """Only checked rules without a violation pass."""
        result = SignoffGenerator.evaluate_drc_report(report)
        assert (result.check_name, result.passed, result.details) == ("DRC", passed, details)
        assert result.metric == float(details.rpartition("=")[2])

    @pytest.mark.parametrize(
        ("report", "unread"),
        [
            ("", "rules_checked, rules_broken, violations"),
            ("rules_checked 239\nviolations 0\n", "rules_broken"),
            ("rules_checked 239\nrules_broken 0\nviolations inf\n", "violations"),
            ("rules_checked 1\nrules_broken 0\nviolations 0\nviolations 0\n", "violations"),
        ],
    )
    def test_an_incomplete_report_of_the_design_rules_does_not_pass(
        self, report: str, unread: str
    ) -> None:
        """A number that is missing or stated twice is named."""
        result = SignoffGenerator.evaluate_drc_report(report)
        assert not result.passed
        assert result.details == f"the report states no value for {unread}"
        assert math.isnan(result.metric)

    def test_the_broken_design_rules_are_listed(self) -> None:
        """A rule stands with its number of violations; other lines of the report do not count."""
        report = (
            "rules_checked 239\nrules_broken 2\nviolations 3\n"
            "violation m1.1 2\nviolation via.4a 1\nleft_out antennas\n"
        )
        assert SignoffGenerator.drc_violations(report) == [
            DRCViolation("m1.1", 2),
            DRCViolation("via.4a", 1),
        ]
        assert SignoffGenerator.drc_violations("rules_checked 239\nviolations 0\n") == []

    @pytest.mark.parametrize(
        ("counts", "passed"),
        [
            ((0, 31, 1547, 191, 39), True),
            ((1, 31, 1547, 191, 39), False),
            ((0, 0, 1547, 191, 39), False),
            ((0, 31, 0, 191, 39), False),
            ((0, 31, 1547, 0, 39), False),
            ((0, 31, 1547, 191, 0), False),
        ],
    )
    def test_the_report_of_the_comparison_is_judged(
        self, counts: tuple[int, ...], passed: bool
    ) -> None:
        """Only compared cells, nets and ports without a difference pass."""
        names = ["differences"]
        names += [f"{what}_compared" for what in ("circuits", "cells", "nets", "ports")]
        report = "".join(f"{name} {count}\n" for name, count in zip(names, counts, strict=True))
        result = SignoffGenerator.evaluate_lvs_report(report)
        assert (result.check_name, result.passed) == ("LVS", passed)
        assert result.details == report.replace(" ", "=").replace("\n", " ").strip()
        assert result.metric == counts[0]

    @pytest.mark.parametrize(
        ("report", "unread"),
        [
            (
                "",
                "differences, circuits_compared, cells_compared, nets_compared, ports_compared",
            ),
            (
                "differences 0\ndifferences 0\ncircuits_compared 3\ncells_compared 3\n"
                "nets_compared nan\nports_compared 4\n",
                "differences, nets_compared",
            ),
        ],
    )
    def test_an_incomplete_report_of_the_comparison_does_not_pass(
        self, report: str, unread: str
    ) -> None:
        """A number that is missing, unknown or stated twice is named."""
        result = SignoffGenerator.evaluate_lvs_report(report)
        assert not result.passed
        assert result.details == f"the report states no value for {unread}"
        assert math.isnan(result.metric)

    def test_timing_pass(self) -> None:
        """Met timing passes the STA check."""
        result = SignoffGenerator.evaluate_timing(wns=0.5, tns=0.0, clock_period_ns=10.0)
        assert result.passed is True
        assert result.check_name == "STA"

    def test_timing_fail(self) -> None:
        """Negative slack fails the STA check."""
        result = SignoffGenerator.evaluate_timing(wns=-0.3, tns=-5.0, clock_period_ns=10.0)
        assert result.passed is False

    @pytest.mark.parametrize(
        ("wns", "tns"),
        [(0.0, -0.1), (math.nan, 0.0), (0.0, math.nan)],
        ids=["total", "undefined worst", "undefined total"],
    )
    def test_timing_needs_both_numbers(self, wns: float, tns: float) -> None:
        """A worst slack of zero does not outweigh a negative or an unknown total."""
        assert not SignoffGenerator.evaluate_timing(wns=wns, tns=tns, clock_period_ns=10.0).passed

    def test_power_pass(self) -> None:
        """Power within the budget passes the power check."""
        result = SignoffGenerator.evaluate_power(3.0, 0.5, 10.0)
        assert result.passed is True

    def test_power_fail(self) -> None:
        """Power over the budget fails the power check."""
        result = SignoffGenerator.evaluate_power(8.0, 3.0, 10.0)
        assert result.passed is False

    def test_area_pass(self) -> None:
        """A utilisation of 60 percent passes the area check."""
        result = SignoffGenerator.evaluate_area(5000, 150000, 250000)
        assert result.passed is True

    def test_area_fail(self) -> None:
        """A utilisation of 96 percent, over 85, fails."""
        result = SignoffGenerator.evaluate_area(50000, 240000, 250000)
        assert result.passed is False


MET = {
    "setup_worst_slack_ns": 0.6,
    "setup_total_negative_slack_ns": 0.0,
    "hold_worst_slack_ns": 0.05,
    "hold_total_negative_slack_ns": 0.0,
    "drivers_without_wires": 0,
    "constraints_complete": 1,
    "checked_endpoints": 6,
    "unchecked_endpoints": 0,
    "limit_violations": 0,
}


def _report(values: dict[str, float]) -> str:
    """Write measured values as the timing script does."""
    return "".join(f"{name} {value}\n" for name, value in values.items())


class TestTimingReport:
    """The measured values of the timing script become a decision."""

    def test_all_values_met(self) -> None:
        """A complete report passes with the smaller worst slack as its metric."""
        judged = SignoffGenerator.evaluate_timing_report(_report(MET), 2.0)
        assert (judged.check_name, judged.passed, judged.metric) == ("STA", True, 0.05)
        assert "hold_worst_slack_ns=0.05" in judged.details
        assert judged.details.endswith("period=2.000ns")

    def test_slacks_of_exactly_zero_are_met(self) -> None:
        """A path that arrives just in time is in time."""
        exact = MET | {"setup_worst_slack_ns": 0.0, "hold_worst_slack_ns": 0.0}
        assert SignoffGenerator.evaluate_timing_report(_report(exact), 2.0).passed

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            ("setup_worst_slack_ns", -0.001),
            ("setup_total_negative_slack_ns", -0.001),
            ("hold_worst_slack_ns", -0.001),
            ("hold_total_negative_slack_ns", -0.001),
            ("drivers_without_wires", 1),
            ("constraints_complete", 0),
            ("checked_endpoints", 0),
            ("unchecked_endpoints", 1),
            ("limit_violations", 1),
        ],
    )
    def test_one_value_that_is_not_met_decides(self, name: str, value: float) -> None:
        """Each value alone turns the decision and is stated in the result."""
        judged = SignoffGenerator.evaluate_timing_report(_report(MET | {name: value}), 2.0)
        assert not judged.passed
        assert f"{name}={value:g}" in judged.details

    @pytest.mark.parametrize("name", list(MET))
    @pytest.mark.parametrize(
        "fault", ["missing", "not a number", "not finite", "no number", "stated twice"]
    )
    def test_a_value_that_cannot_be_read_is_not_met(self, name: str, fault: str) -> None:
        """A report that does not state a value names it and never passes."""
        lines = {key: f"{key} {value}\n" for key, value in MET.items()}
        lines[name] = {
            "missing": "",
            "not a number": f"{name} nan\n",
            "not finite": f"{name} inf\n",
            "no number": f"{name}\n",
            "stated twice": lines[name] * 2,
        }[fault]
        judged = SignoffGenerator.evaluate_timing_report("".join(lines.values()), 2.0)
        assert not judged.passed
        assert judged.details == f"the report states no value for {name}"
        assert math.isnan(judged.metric)

    def test_an_empty_report_names_every_value(self) -> None:
        """An empty file is no verdict."""
        judged = SignoffGenerator.evaluate_timing_report("", 2.0)
        assert not judged.passed
        assert all(name in judged.details for name in MET)
