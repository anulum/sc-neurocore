# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Binding of FPGA packet summaries to route evidence

"""Project routed measurements into the synthesis record and published packet summaries."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from sc_neurocore.safety_cert._route_replay import ROUTE_REPORT
from sc_neurocore.safety_cert._vivado_route_evidence import ZYNQ_TARGETS

SYNTHESIS_RECORD = "synthesis/synthesis.json"
ESTIMATE_COMPARISON = "synthesis/estimate_vs_real.json"
EVIDENCE_SUMMARY = "evidence.json"
EVIDENCE_TEXT = "evidence.txt"
SUMMARY_FILES = (SYNTHESIS_RECORD, ESTIMATE_COMPARISON, EVIDENCE_SUMMARY, EVIDENCE_TEXT)
_ICE40_INCOMPLETE = "Out-of-context iCE40 routing has no recorded completed route"
_ROUTE_SENTENCE_PREFIXES = (
    "No place and route:",
    "Vivado routed ",
    "Out-of-context Vivado routing produced ",
    "nextpnr-ecp5 routed ",
    "Out-of-context ECP5 routing produced ",
    "nextpnr-ice40 placed and routed ",
    _ICE40_INCOMPLETE,
)


def estimate_comparison(report: Mapping[str, Any], *, packed: bool) -> dict[str, Any]:
    """Project the retained route and its resource estimate into their comparison report."""
    route = report.get("place_and_route") or {}
    comparison = {
        "estimate": report["estimate"],
        "core_logic_cells": report.get("core_logic_cells"),
        "fmax": route.get("fmax"),
        "estimate_comparison": report.get("estimate_comparison"),
        "estimate_check": next(
            (check for check in report["checks"] if check["name"] == "estimate"), None
        ),
    }
    if packed:
        comparison["packed_resources"] = route.get("utilisation")
        comparison["timing_scope"] = report.get("timing_scope")
    return comparison


def routing_outcome(route: Mapping[str, Any]) -> str:
    """Render the single-line routing outcome shown in the text summary."""
    outcome = route.get("verdict") or f"unavailable ({route.get('reason')})"
    return f"Place and route ({route['target']}, {route['clock_mhz']} MHz): {outcome}"


def routing_statement(route: Mapping[str, Any] | None) -> tuple[bool, str]:
    """Render the packet boundary entry for completed, failed or unavailable routing."""
    if route is None:
        return False, "No place and route: none was run for this packet."
    if route["status"] != "run":
        return False, f"No place and route: {route['reason']}."
    checks = ", ".join(f"{name} {verdict}" for name, verdict in route["checks"].items())
    if route.get("tool") == "vivado":
        if route["router_completed"]:
            return True, (
                f"Vivado routed the {route['target']} core out of context at a "
                f"{route['clock_mhz']} MHz constraint with verdict {route['verdict']} "
                f"({checks}). Internal setup results are in synthesis/pnr_report.json."
            )
        return False, (
            f"Out-of-context Vivado routing produced no completed result ({checks}). "
            "Details are in synthesis/pnr_report.json."
        )
    if route.get("tool") == "nextpnr-ecp5":
        if route["router_completed"]:
            return True, (
                f"nextpnr-ecp5 routed the pinless ECP5 core at a {route['clock_mhz']} MHz "
                f"constraint with verdict {route['verdict']} ({checks}). The packed "
                "resources and internal clock results are in synthesis/pnr_report.json."
            )
        return False, (
            f"Out-of-context ECP5 routing produced no completed route ({checks}). "
            "Details are in synthesis/pnr_report.json."
        )
    if route.get("router_completed") is not True:
        return False, (
            f"{_ICE40_INCOMPLETE} ({checks}). "
            "Details are in synthesis/pnr_report.json and synthesis/estimate_vs_real.json."
        )
    return True, (
        "nextpnr-ice40 placed and routed the design out of context, in a five-pin "
        f"shift-register harness, for the {route['target']} target at "
        f"{route['clock_mhz']} MHz with resource-feedback verdict {route['verdict']} "
        f"({checks}); the routed figures and the engine's static estimate set against "
        "them are in synthesis/pnr_report.json and synthesis/estimate_vs_real.json."
    )


def _object(data: bytes) -> dict[str, Any]:
    """Read a JSON record from bytes already checked against the packet manifest."""
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("expected an object")
    return value


def _ordered_route(
    route: Mapping[str, Any],
    members: Mapping[str, bytes],
    manifest: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Check every copy of a backend's routing verdict and restore its check order for rendering."""
    target = route["target"]
    backend = (
        "vivado"
        if target in ZYNQ_TARGETS
        else "nextpnr-ecp5"
        if target == "ecp5"
        else "nextpnr-ice40"
    )
    clock = route["clock_mhz"]
    if type(clock) is not int or clock <= 0 or route["tool"] != backend:
        raise ValueError("invalid route configuration")
    if route["status"] == "unavailable":
        if ROUTE_REPORT in members or ESTIMATE_COMPARISON in members or "verdict" in route:
            raise ValueError("unavailable route claims measured results")
        return dict(route)
    if route["status"] != "run":
        raise ValueError("unknown route status")
    report = _object(members[ROUTE_REPORT])
    comparison = _object(members[ESTIMATE_COMPARISON])
    checks = {check["name"]: check["verdict"] for check in report["checks"]}
    if (
        report["target"] != target
        or report["clock_mhz"] != clock
        or report["verdict"] != route["verdict"]
        or checks != route["checks"]
        or route["report"] != ROUTE_REPORT
        or route["report_sha256"] != manifest[ROUTE_REPORT]["sha256"]
        or route["estimate_vs_real"] != ESTIMATE_COMPARISON
        or route["estimate_vs_real_sha256"] != manifest[ESTIMATE_COMPARISON]["sha256"]
        or comparison != estimate_comparison(report, packed=backend != "nextpnr-ice40")
    ):
        raise ValueError("route records disagree")
    completed = (report.get("place_and_route") or {}).get("success", False)
    # Older iCE40 packets store completion only in the retained route report.
    recorded_completion = route.get(
        "router_completed", completed if backend == "nextpnr-ice40" else None
    )
    if not isinstance(completed, bool) or recorded_completion is not completed:
        raise ValueError("route completion disagrees")
    for field, path in (
        ("target_rtl", "synthesis/target.sv"),
        ("tool_script", "synthesis/route.tcl"),
    ):
        digest = f"{field}_sha256"
        if digest in report and (
            route[field] != path
            or manifest[path]["sha256"] != route[digest]
            or report[digest] != route[digest]
        ):
            raise ValueError("route source digests disagree")
    return {**route, "checks": checks, "router_completed": completed}


def _routing_lines(lines: list[str]) -> list[str]:
    """Select the route outcome and boundary statements from an evidence summary."""
    return [
        line.removeprefix("- ")
        for line in lines
        if line.removeprefix("- ").startswith(("Place and route (", *_ROUTE_SENTENCE_PREFIXES))
    ]


def route_summary_problem(
    members: Mapping[str, bytes],
    manifest: Mapping[str, Mapping[str, Any]],
    graph: object,
) -> str | None:
    """Detect disagreements between packet route measurements and the public results."""
    if not any(name in members for name in (SYNTHESIS_RECORD, EVIDENCE_SUMMARY, EVIDENCE_TEXT)):
        return None
    try:
        synthesis = _object(members[SYNTHESIS_RECORD])
        evidence = _object(members[EVIDENCE_SUMMARY])
        text = members[EVIDENCE_TEXT].decode("utf-8")
        if evidence["synthesis"] != synthesis or evidence["graph"] != graph:
            return "evidence summary does not match the recorded synthesis or graph"
        if "report" in synthesis and (
            manifest[synthesis["report"]]["sha256"] != synthesis["report_sha256"]
        ):
            return "synthesis report does not match the recorded synthesis"
        boundary = evidence["boundary"]
        established_lines = _routing_lines(boundary["establishes"])
        missing_lines = _routing_lines(boundary["does_not_establish"])
        text_lines = _routing_lines(text.splitlines())
        if "place_and_route" not in synthesis:
            if ROUTE_REPORT in members or ESTIMATE_COMPARISON in members:
                return "route measurements have no synthesis record"
            _, absence = routing_statement(None)
            if (
                established_lines
                or missing_lines not in ([], [absence])
                or text_lines not in ([], [absence])
            ):
                return "evidence summaries claim routing without a recorded route"
            return None
        route = _ordered_route(synthesis["place_and_route"], members, manifest)
        if route["target"] != synthesis["target"]:
            return "routing target does not match the recorded synthesis"
        established, statement = routing_statement(route)
        expected = ([statement], []) if established else ([], [statement])
        if (established_lines, missing_lines) != expected or text_lines != [
            routing_outcome(route),
            statement,
        ]:
            return "evidence summaries do not match the recorded route"
    except (AttributeError, KeyError, TypeError, ValueError):
        return "packet synthesis or route summary is incomplete or inconsistent"
    return None
