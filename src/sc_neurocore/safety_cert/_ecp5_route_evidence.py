# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Out-of-context ECP5 evidence for compiler graphs

"""Route emitted ECP5 core RTL and compare packed resources within calibration."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sc_neurocore.studio.resource_feedback import (
    CALIBRATION_TOOLCHAIN,
    PASS,
    SCHEMA_VERSION,
    UNDETERMINED,
    VIOLATION,
    _check,
    _ToolFailure,
    _version,
    _yosys,
    overall_verdict,
    timing_met,
    with_instanced_primitives,
)
from sc_neurocore.studio.synthesis import _resolve_eda_tool, _run_eda_command

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sc_neurocore.studio.resource_feedback import FeedbackGraph


_DEVICE = "LFE5U-25F-CABGA381-6"
_RESOURCES = (
    ("TRELLIS_COMB", "logic_cell_budget", "logic_upper_bound"),
    ("TRELLIS_FF", "register_budget", "register_upper_bound"),
    ("DP16KD", "ram_block_budget", "memory_upper_bound"),
    ("MULT18X18D", "dsp_budget", "dsp_upper_bound"),
)


def _route(yosys: str, nextpnr: str, top: str, source: bytes, clock: int, timeout: float) -> Any:
    """Synthesise the core once and read the router's actual out-of-context report."""
    with tempfile.TemporaryDirectory(prefix="scn-ecp5-route-") as scratch:
        root = Path(scratch)
        (root / "design.sv").write_bytes(source)
        _yosys(
            yosys,
            f"read_verilog -sv design.sv; synth_ecp5 -top {top}; "
            "delete t:$scopeinfo; write_json design.json",
            root,
            timeout,
            None,
        )
        outcome = _run_eda_command(
            [
                nextpnr,
                "--25k",
                "--package",
                "CABGA381",
                "--speed",
                "6",
                "--out-of-context",
                "--json",
                "design.json",
                "--freq",
                str(clock),
                "--seed",
                "1",
                "--timing-allow-fail",
                "--report",
                "route.json",
            ],
            cwd=root,
            timeout_seconds=timeout,
        )
        if outcome.returncode != 0:
            excerpt = (outcome.stdout + outcome.stderr)[-500:].strip()
            raise _ToolFailure(f"nextpnr-ecp5 exited {outcome.returncode}: {excerpt}")
        return json.loads((root / "route.json").read_text(encoding="utf-8"))


def _packed_resources(
    measurements: object, device: Mapping[str, Any]
) -> tuple[dict[str, dict[str, int]], dict[str, Any]]:
    """Bind router utilisation to the capacity of the selected part."""
    resources: dict[str, dict[str, int]] = {}
    if isinstance(measurements, dict):
        for resource, budget, _ in _RESOURCES:
            row = measurements.get(resource)
            if not isinstance(row, dict) or row.get("available") != device[budget]:
                continue
            used = row.get("used")
            if type(used) is int and used >= 0:
                resources[resource] = {"used": used, "available": device[budget]}
    if len(resources) != len(_RESOURCES):
        return resources, _check("logic_fits_device", UNDETERMINED, "incomplete ECP5 utilisation")
    exceeded = [name for name, counts in resources.items() if counts["used"] > counts["available"]]
    return resources, _check("logic_fits_device", VIOLATION if exceeded else PASS, exceeded)


def _routed_clocks(raw: object, clock: int) -> dict[str, dict[str, float]]:
    """Accept complete clocks measured against the requested routing constraint."""
    if not isinstance(raw, dict):
        return {}
    for measurement in raw.values():
        if not isinstance(measurement, dict) or measurement.get("constraint") != clock:
            return {}
        achieved = measurement.get("achieved")
        if (
            isinstance(achieved, bool)
            or not isinstance(achieved, int | float)
            or not math.isfinite(achieved)
            or achieved <= 0
        ):
            return {}
    return raw


def _resource_estimate_check(
    estimate: Mapping[str, Any],
    versions: Mapping[str, str],
    resources: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    """Compare the core's packed counts when the measured units and tools match."""
    if (
        CALIBRATION_TOOLCHAIN["yosys"] not in versions["yosys"]
        or "Version 0.6-3build5" not in versions["nextpnr-ecp5"]
        or estimate["logic_unit"] != "TRELLIS_COMB"
        or estimate["memory_unit"] != "DP16KD"
    ):
        return _check("estimate", UNDETERMINED, "calibration toolchain or resource units differ")
    if len(resources) != len(_RESOURCES):
        return _check("estimate", UNDETERMINED, "incomplete packed core utilisation")
    exceeded = [
        f"{resource}: {resources[resource]['used']} > {estimate[bound]}"
        for resource, _, bound in _RESOURCES
        if resources[resource]["used"] > estimate[bound]
    ]
    return _check("estimate", VIOLATION if exceeded else PASS, exceeded or "within packed bounds")


def record_ecp5_run(
    result: dict[str, Any],
    estimate: Mapping[str, Any],
    versions: Mapping[str, str],
    report: Any,
    *,
    clock_mhz: int,
) -> dict[str, Any]:
    """Record one nextpnr-ecp5 router report into the route result.

    Parameters
    ----------
    result : dict
        Route result with its ``checks`` list; completed in place.
    estimate : mapping
        The emitter's report for the routed RTL: the part's budgets and the calibrated bounds.
    versions : mapping of str to str
        The ``yosys`` and ``nextpnr-ecp5`` version lines of the run.
    report : object
        The router's ``--report`` JSON as nextpnr wrote it.
    clock_mhz : int
        The routing constraint the run was given, in MHz.

    Returns
    -------
    dict
        ``result`` with the capacity, timing and estimate checks and the verdict, or an
        undetermined place-and-route check when the report lacks its utilisation or clocks.
    """
    checks = result["checks"]
    try:
        resources, capacity = _packed_resources(report["utilization"], estimate)
        clocks = _routed_clocks(report["fmax"], clock_mhz)
    except (TypeError, KeyError) as failure:
        checks.append(_check("place_and_route", UNDETERMINED, str(failure)))
        return result
    checks.append(capacity)
    timing = timing_met(clocks)
    checks.append(
        _check("timing", PASS if timing else VIOLATION if timing is False else UNDETERMINED, clocks)
    )
    result["place_and_route"] = {
        "success": True,
        "utilisation": resources,
        "fmax": clocks,
        "timing_met": timing,
    }
    result["timing_scope"] = (
        "internal clocks of the pinless core; calibrated harness timing is separate"
    )
    counts = resources.get("TRELLIS_COMB")
    result["core_logic_cells"] = counts["used"] if counts is not None else None
    bounds = estimate["calibrated_estimate"]
    if bounds is None:
        result["estimate_comparison"] = estimate["static_estimate_reason"]
    else:
        comparison = _resource_estimate_check(bounds, versions, resources)
        checks.append(comparison)
        result["estimate_comparison"] = (
            comparison["detail"]
            if comparison["verdict"] == UNDETERMINED
            else "packed core resources compared with the calibrated bounds"
        )
    result["verdict"] = overall_verdict(checks)
    return result


def run_ecp5_feedback(
    graph: FeedbackGraph, target_source: Path, *, clock_mhz: int, timeout_seconds: float
) -> dict[str, Any]:
    """Route ECP5 core RTL and report resource and internal clock outcomes.

    Parameters
    ----------
    graph : FeedbackGraph
        Verified compiler graph to route on LFE5U-25F-CABGA381-6.
    target_source : Path
        Packet member that receives the exact RTL passed to Yosys.
    clock_mhz : int
        Positive router frequency constraint in MHz.
    timeout_seconds : float
        Positive finite limit for each external command.

    Returns
    -------
    dict
        Device, truthful tool and timing outcomes, and comparable resource checks.
    """
    if clock_mhz <= 0 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("ECP5 clock and timeout must be positive and finite")
    source, estimate = graph.emit_sv_with_report(f"ecp5:{_DEVICE}", clock_mhz)
    checks: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "target": "ecp5",
        "device": _DEVICE,
        "clock_mhz": clock_mhz,
        "estimate": dict(estimate),
        "checks": checks,
        "verdict": UNDETERMINED,
    }
    yosys, nextpnr = _resolve_eda_tool("yosys"), _resolve_eda_tool("nextpnr-ecp5")
    if yosys is None or nextpnr is None:
        missing = [name for name, path in (("yosys", yosys), ("nextpnr-ecp5", nextpnr)) if not path]
        checks.append(_check("toolchain", UNDETERMINED, f"not installed: {', '.join(missing)}"))
        return result
    try:
        versions = {
            "yosys": _version(yosys, timeout_seconds),
            "nextpnr-ecp5": _version(nextpnr, timeout_seconds),
        }
    except _ToolFailure as failure:
        checks.append(_check("toolchain", UNDETERMINED, str(failure)))
        return result
    result["toolchain"] = versions
    rtl = with_instanced_primitives(source).encode("utf-8")
    target_source.parent.mkdir(parents=True, exist_ok=True)
    target_source.write_bytes(rtl)
    result["target_rtl_sha256"] = hashlib.sha256(rtl).hexdigest()
    try:
        raw = _route(yosys, nextpnr, graph.name, rtl, clock_mhz, timeout_seconds)
    except (OSError, subprocess.TimeoutExpired, ValueError, _ToolFailure) as failure:
        checks.append(_check("place_and_route", UNDETERMINED, str(failure)))
        return result
    return record_ecp5_run(result, estimate, versions, raw, clock_mhz=clock_mhz)
