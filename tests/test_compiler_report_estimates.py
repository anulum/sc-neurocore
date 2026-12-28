# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cross-check public compiler reports

"""Test equation costs and scenario labels at the public reporting interfaces."""

from __future__ import annotations

import pytest

from sc_neurocore.compiler.deployment import compile_multi_target, format_comparison_table
from sc_neurocore.compiler.intelligence import (
    compare_targets,
    format_comparison_report,
    generate_compilation_report,
)
from sc_neurocore.compiler.platforms import list_profiles


def test_equation_costs_match_on_every_profile() -> None:
    """A unary minus adds no LUTs and division costs one multiplication."""
    equations = {"v": "-(v - E_L)/tau + I*C", "w": "a * b - w"}
    targets = [profile.name for profile in list_profiles()]
    assert {"artix7", "loihi2"} <= set(targets)
    compiled = compile_multi_target(equations, targets)
    compared = compare_targets(equations, targets)
    for name, result, row in zip(targets, compiled, compared, strict=True):
        assert name == result.target == row.target
        width = result.data_width
        expected = (3 * width, 3) if row.dsp_block else (3 * width + 3 * width**2 // 4, 0)
        assert (row.estimated_luts, row.estimated_dsps) == expected
        assert (result.estimated_luts, result.estimated_dsps) == expected
    for table in (format_comparison_table(compiled), format_comparison_report(compared)):
        assert "Resource estimates" in table
        assert "Division counts as multiplication" in table
        assert "achieved timing" in table


@pytest.mark.parametrize("expr", ["-v", "1e-3", "v**2", "+v"])
def test_signs_and_powers_are_not_binary_adds_or_multiplies(expr: str) -> None:
    """The minimum LUT estimate also applies to expressions outside the cost model."""
    for row in (
        compare_targets({"v": expr}, ["artix7"])[0],
        compile_multi_target({"v": expr}, ["artix7"])[0],
    ):
        assert (row.estimated_luts, row.estimated_dsps) == (1, 0)


def test_device_report_separates_scenarios_from_resource_estimates() -> None:
    """The lifecycle total includes manufacturing exactly once."""
    report = generate_compilation_report(
        "neuron", {"v": "-(v - E_L)/tau + I*C", "w": "a * b - w"}, "artix7"
    )
    assert "LUTs: 54" in report and "DSPs: 3" in report
    assert "independent of the workload" in report
    assert "100 mW, 24 h/day, 400 g CO₂/kWh" in report
    assert "Manufacturing: 8.0 kg CO₂" in report
    assert "Annual operation: 0.3504 kg CO₂" in report
    assert "Five-year total including manufacturing: 9.75 kg CO₂" in report
    assert "independent of the target" in report
    assert "0.9 V, 85 °C, 7 nm, base MTTF 1,000,000 h" in report


def test_scenario_sections_can_be_disabled_independently() -> None:
    """Disabling a scenario removes its assumptions and leaves the equation estimate."""
    for carbon in (True, False):
        for reliability in (True, False):
            report = generate_compilation_report(
                "neuron_cell",
                {"v": "a/b"},
                "artix7",
                include_carbon=carbon,
                include_reliability=reliability,
            )
            assert ("CO₂" in report) == carbon
            assert ("MTTF" in report) == reliability
            assert "DSPs: 1" in report


def test_empty_target_lists_return_no_rows() -> None:
    """No target means neither API should emit a placeholder row or read an equation."""
    assert compile_multi_target({}, []) == []
    assert compile_multi_target({"v": "a ? b : c"}, []) == []
    assert compare_targets({}, []) == []
    assert compare_targets({"v": "a ? b : c"}, []) == []


def test_report_keeps_metadata_for_non_python_equations() -> None:
    """An opaque expression cannot support an operator estimate."""
    report = generate_compilation_report("neuron_cell", {"v": "a ? b : c"}, "artix7")
    assert "Unavailable" in report and "LUTs:" not in report
    assert "artix7" in report and "neuron_cell" in report
