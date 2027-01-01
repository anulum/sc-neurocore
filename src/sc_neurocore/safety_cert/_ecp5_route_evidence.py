# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Out-of-context ECP5 evidence for compiler graphs

"""Route emitted ECP5 core RTL and compare packed resources within calibration."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sc_neurocore.hdl.assembly import assemble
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
)
from sc_neurocore.studio.synthesis import _resolve_eda_tool, _run_eda_command
from sc_neurocore.studio.synthesis_profiles import _DEVICE_CAPACITY

if TYPE_CHECKING:
    from sc_neurocore.studio.resource_feedback import FeedbackGraph


ECP5_DEVICE = "LFE5U-25F-CABGA381-6"

ECP5_REPLAY_ROOT = "synthesis/ecp5_replay"
ECP5_REPLAY_FILES = ("synth.ys", "design.json", "route.json")
_ECP5_REPLAY_BUDGETS = {
    key: _DEVICE_CAPACITY["ecp5"][unit]
    for key, unit in (
        ("logic_cell_budget", "luts"),
        ("register_budget", "ffs"),
        ("ram_block_budget", "brams"),
        ("dsp_budget", "dsps"),
    )
}
_RESOURCES = (
    ("TRELLIS_COMB", "logic_cell_budget", "logic_upper_bound"),
    ("TRELLIS_FF", "register_budget", "register_upper_bound"),
    ("DP16KD", "ram_block_budget", "memory_upper_bound"),
    ("MULT18X18D", "dsp_budget", "dsp_upper_bound"),
)


def ecp5_router_arguments(clock_mhz: int) -> list[str]:
    """Return the seeded, pinless nextpnr invocation for the calibrated part."""
    return [
        "--25k",
        "--package",
        "CABGA381",
        "--speed",
        "6",
        "--out-of-context",
        "--json",
        "design.json",
        "--freq",
        str(clock_mhz),
        "--seed",
        "1",
        "--timing-allow-fail",
        "--report",
        "route.json",
    ]


def _route(
    yosys: str,
    nextpnr: str,
    top: str,
    source: bytes,
    clock: int,
    timeout: float,
    *,
    retain_inputs: bool,
) -> tuple[object, dict[str, bytes]]:
    """Synthesise the core and optionally retain the exact tool inputs."""
    script = (
        f"read_verilog -sv design.sv; synth_ecp5 -top {top}; "
        "delete t:$scopeinfo; write_json design.json"
    )
    with tempfile.TemporaryDirectory(prefix="scn-ecp5-route-") as scratch:
        root = Path(scratch)
        (root / "design.sv").write_bytes(source)
        _yosys(yosys, script, root, timeout, None)
        outcome = _run_eda_command(
            [nextpnr, *ecp5_router_arguments(clock)],
            cwd=root,
            timeout_seconds=timeout,
        )
        if outcome.returncode != 0:
            excerpt = (outcome.stdout + outcome.stderr)[-500:].strip()
            raise _ToolFailure(f"nextpnr-ecp5 exited {outcome.returncode}: {excerpt}")
        report = (root / "route.json").read_bytes()
        raw = json.loads(report.decode("utf-8"))
        files = (
            {
                "synth.ys": script.encode("utf-8"),
                "design.json": (root / "design.json").read_bytes(),
                "route.json": report,
            }
            if retain_inputs
            else {}
        )
        return raw, files


def _retain_replay(
    target_source: Path, files: Mapping[str, bytes], clock_mhz: int
) -> dict[str, object]:
    """Publish the completed tool inputs to a new directory beside the target RTL."""
    root = target_source.parent / Path(ECP5_REPLAY_ROOT).name
    root.mkdir(parents=True)
    for name, data in files.items():
        (root / name).write_bytes(data)
    return {
        "root": ECP5_REPLAY_ROOT,
        "yosys_scripts": ["synth.ys"],
        "router": "nextpnr-ecp5",
        "arguments": ecp5_router_arguments(clock_mhz),
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }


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
            or not 0 < achieved <= sys.float_info.max
        ):
            return {}
    return raw


def ecp5_replay_measurements(
    report: object, estimate: object, clock_mhz: int
) -> tuple[dict[str, dict[str, int]], dict[str, dict[str, float]]] | None:
    """Return complete raw replay measurements bound to the calibrated part.

    Parameters
    ----------
    report : object
        Parsed nextpnr report with resource and clock measurements.
    estimate : object
        Emitter estimate whose capacity fields must match the device profile.
    clock_mhz : int
        Frequency constraint in MHz recorded for this route.

    Returns
    -------
    tuple[dict[str, dict[str, int]], dict[str, dict[str, float]]] | None
        Normalized resource and clock tables, or None for inconsistent input.
        An explicitly empty clock table is valid for a clockless design.
    """
    if (
        not isinstance(report, dict)
        or not isinstance(estimate, Mapping)
        or any(estimate.get(key) != budget for key, budget in _ECP5_REPLAY_BUDGETS.items())
    ):
        return None
    resources, capacity = _packed_resources(report.get("utilization"), _ECP5_REPLAY_BUDGETS)
    raw_clocks = report.get("fmax")
    clocks = _routed_clocks(raw_clocks, clock_mhz)
    if capacity["verdict"] == UNDETERMINED or raw_clocks != clocks:
        return None
    return resources, clocks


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
    result : dict[str, Any]
        Route result with its ``checks`` list; completed in place.
    estimate : Mapping[str, Any]
        The emitter's report for the routed RTL: the part's budgets and the calibrated bounds.
    versions : Mapping[str, str]
        The ``yosys`` and ``nextpnr-ecp5`` version lines of the run.
    report : Any
        The router's ``--report`` JSON as nextpnr wrote it.
    clock_mhz : int
        The routing constraint the run was given, in MHz.

    Returns
    -------
    dict[str, Any]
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
    graph: FeedbackGraph,
    target_source: Path,
    *,
    clock_mhz: int,
    timeout_seconds: float,
    retain_inputs: bool = False,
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
    retain_inputs : bool, default=False
        Retain the synthesis script, netlist and raw report for a route
        with complete measurements bound to the calibrated device.

    Returns
    -------
    dict[str, Any]
        Device, truthful tool and timing outcomes, and comparable resource checks.

    Raises
    ------
    ValueError
        If the clock or the time limit is not positive and finite.

    Notes
    -----
    A called function raises ``FileExistsError`` if retention is requested and the target RTL or
    replay directory exists.
    """
    if clock_mhz <= 0 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("ECP5 clock and timeout must be positive and finite")
    source, estimate = graph.emit_sv_with_report(f"ecp5:{ECP5_DEVICE}", clock_mhz)
    checks: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "target": "ecp5",
        "device": ECP5_DEVICE,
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
    rtl = assemble(source, ice40=False)
    target_source.parent.mkdir(parents=True, exist_ok=True)
    if retain_inputs:
        with target_source.open("xb") as output:
            output.write(rtl)
    else:
        target_source.write_bytes(rtl)
    result["target_rtl_sha256"] = hashlib.sha256(rtl).hexdigest()
    try:
        raw, replay_files = _route(
            yosys, nextpnr, graph.name, rtl, clock_mhz, timeout_seconds, retain_inputs=retain_inputs
        )
    except (OSError, subprocess.TimeoutExpired, ValueError, _ToolFailure) as failure:
        checks.append(_check("place_and_route", UNDETERMINED, str(failure)))
        return result
    record_ecp5_run(result, estimate, versions, raw, clock_mhz=clock_mhz)
    if replay_files and ecp5_replay_measurements(raw, estimate, clock_mhz) is not None:
        result["replay"] = _retain_replay(target_source, replay_files, clock_mhz)
    return result
