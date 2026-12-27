# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Judge of the report about crossings between clocks

"""Focused suite: the judge of the report, and what the script takes from its arguments."""

from __future__ import annotations

import math

import pytest

from sc_neurocore.asic_flow.asic_flow import CDCCheckGenerator, DesignParams, PDKConfig, PDKType

NAMES = ("registers", "crossings", "synchronised", "held", "unsafe", "converging")


@pytest.mark.parametrize(
    ("counts", "passed", "faults"),
    [
        ((20, 5, 3, 2, 0, 0), True, 0.0),
        ((20, 0, 0, 0, 0, 0), True, 0.0),
        ((20, 5, 3, 1, 1, 0), False, 1.0),
        ((20, 5, 3, 2, 0, 2), False, 2.0),
        ((20, 6, 3, 2, 0, 0), False, 0.0),
        ((0, 0, 0, 0, 0, 0), False, 0.0),
    ],
    ids=["safe", "one clock", "unsafe", "meeting", "not all judged", "no register"],
)
def test_the_report_is_judged(counts: tuple[int, ...], passed: bool, faults: float) -> None:
    """Every crossing has to be synchronised or held."""
    lines = [f"{name} {count}" for name, count in zip(NAMES, counts, strict=True)]
    verdict = CDCCheckGenerator.evaluate_report(
        "\n".join([*lines, "fault a from b: logic lies before it"])
    )
    assert (verdict.check_name, verdict.passed, verdict.metric) == ("CDC", passed, faults)
    assert verdict.details == " ".join(line.replace(" ", "=") for line in lines)


@pytest.mark.parametrize(
    ("report", "unread"),
    [
        ("", ", ".join(NAMES)),
        ("registers 2\ncrossings 0\nsynchronised 0\nheld 0\nunsafe 0\n", "converging"),
        (
            "registers 2\ncrossings 0\ncrossings 0\nsynchronised 0\nheld x\nunsafe 0\n"
            "converging 0\n",
            "crossings, held",
        ),
    ],
)
def test_an_incomplete_report_does_not_pass(report: str, unread: str) -> None:
    """A number that is missing, unreadable or stated twice is named."""
    verdict = CDCCheckGenerator.evaluate_report(report)
    assert not verdict.passed
    assert verdict.details == f"the report states no value for {unread}"
    assert math.isnan(verdict.metric)


def test_the_script_states_clocks_and_patterns() -> None:
    """A backslash before a bracket reaches the tool."""
    script = CDCCheckGenerator.generate(
        DesignParams(top_module="bridge"),
        ["wr_clk", "rd_clk"],
        PDKConfig.from_pdk_type(PDKType.SKY130).with_pdk_root("/opt/pdk"),
        gray_coded=(r"wr\[*",),
        independent=(r"level\[*",),
    )
    assert "set clocks [list {wr_clk} {rd_clk}]\n" in script
    assert "set gray_coded [list {wr\\[*}]\nset held [list ]\n" in script
    assert "set independent [list {level\\[*}]\n" in script
    assert "read_verilog synth_bridge.v\n" in script
    assert "read_liberty /opt/pdk/sky130A/" in script


@pytest.mark.parametrize("pdk", [None, PDKConfig(PDKType.SKY130)])
def test_a_process_without_cells_gives_a_script_that_only_refuses(pdk: PDKConfig | None) -> None:
    """Without a Liberty file the script reads no netlist and writes no report."""
    script = CDCCheckGenerator.generate(DesignParams(top_module="bridge"), pdk=pdk)
    assert script == (
        "# SC-NeuroCore clock crossings of bridge — OpenSTA, run with: sta -exit\n"
        "puts stderr {error: the check needs a process with a Liberty file}\n"
        "exit 1\n"
    )
