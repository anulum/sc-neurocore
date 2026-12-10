# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verification of retained Vivado routing evidence

"""Compare the Vivado replay recipe and its measured reports to the packet."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sc_neurocore.safety_cert._vivado_route_evidence import (
    VIVADO_REPLAY_FILES,
    ZYNQ_TARGETS,
    _metadata,
    _resources,
    _route_measurements,
)
from sc_neurocore.safety_cert._vivado_runner import vivado_arguments

VIVADO_REPLAY_REPORTS = (
    "synthesis/vivado_design.tsv",
    "synthesis/vivado_synthesis.txt",
    "synthesis/vivado_timing.tsv",
    "synthesis/vivado_utilization.txt",
)


def _measurement_problem(
    report: Mapping[str, Any], raw_reports: Mapping[str, bytes], part: str, prefix: str, clock: int
) -> str | None:
    """Check that the synthesis and route summary agree with the original tool output."""
    try:
        design = _metadata(
            raw_reports["synthesis/vivado_design.tsv"].decode("utf-8"), "vivado_design.tsv"
        )
        version = design["version"]
        _resources(raw_reports["synthesis/vivado_synthesis.txt"].decode("utf-8"), prefix)
        resources, clocks = _route_measurements(
            {name.removeprefix("synthesis/"): data for name, data in raw_reports.items()},
            prefix,
            clock,
        )
    except (KeyError, OverflowError, ValueError):
        return "Vivado replay reports contain incomplete or invalid measurements"
    synthesis = report["synthesis"]
    if (
        design.get("part") != part
        or synthesis.get("version") != version
        or report.get("toolchain") != {"vivado": version}
    ):
        return "Vivado replay design report does not match the recorded part and tool version"
    timing_met = clocks["design_clk"]["slack_ns"] >= 0 if clocks else None
    route = report.get("place_and_route")
    if (
        not isinstance(route, dict)
        or route.get("success") is not True
        or route.get("utilisation") != resources
        or route.get("fmax") != clocks
        or route.get("timing_met") is not timing_met
        or report.get("core_logic_cells") != resources[f"{prefix} LUTs"]["used"]
    ):
        return "Vivado replay reports do not match the recorded route"
    return None


def vivado_replay_problem(
    report: Mapping[str, Any],
    recipe: Mapping[str, Any],
    raw_reports: Mapping[str, bytes],
    manifest: Mapping[str, Mapping[str, Any]],
    graph: object,
) -> str | None:
    """Find a Vivado replay inconsistency using only verified packet bytes."""
    target, clock = report.get("target"), report.get("clock_mhz")
    if not isinstance(target, str) or target not in ZYNQ_TARGETS:
        return "Vivado replay recipe requires a supported Zynq target"
    part, prefix = ZYNQ_TARGETS[target]
    if (
        type(clock) is not int
        or clock <= 0
        or not isinstance(graph, str)
        or not graph
        or report.get("device") != part
        or recipe.get("root") != "synthesis"
        or recipe.get("tool") != "vivado"
        or recipe.get("arguments") != vivado_arguments((part, graph, str(clock)))
    ):
        return "Vivado replay recipe does not match the recorded Zynq route"
    members = {
        name: manifest[f"synthesis/{name}"]["sha256"]
        for name in VIVADO_REPLAY_FILES
        if f"synthesis/{name}" in manifest
    }
    if len(members) != len(VIVADO_REPLAY_FILES):
        return "Vivado replay member set is incomplete"
    if recipe.get("sha256") != members:
        return "Vivado replay digests do not match the manifest"
    if (
        report.get("target_rtl_sha256") != members["target.sv"]
        or report.get("tool_script_sha256") != members["route.tcl"]
    ):
        return "Vivado replay RTL and Tcl do not match the recorded inputs"
    synthesis = report.get("synthesis")
    if (
        not isinstance(synthesis, dict)
        or synthesis.get("status") != "completed"
        or synthesis.get("target") != target
        or synthesis.get("tool") != "vivado"
        or synthesis.get("report") != "synthesis/vivado_synthesis.txt"
        or synthesis.get("report_sha256") != members["vivado_synthesis.txt"]
    ):
        return "Vivado replay synthesis does not match the recorded synthesis"
    return _measurement_problem(report, raw_reports, part, prefix, clock)
