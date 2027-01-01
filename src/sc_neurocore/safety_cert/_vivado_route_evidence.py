# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Out-of-context Zynq evidence for compiler graphs

"""Capture Vivado synthesis and routed timing for calibrated Zynq parts.

The Vivado process itself runs in :mod:`sc_neurocore.safety_cert._vivado_runner`. Everything here
reads the run's reports as bytes, so each refusal and measurement is checked against recorded real
output.
"""

from __future__ import annotations

import hashlib
import math
from typing import TYPE_CHECKING, Any

from sc_neurocore.safety_cert._vivado_runner import run_vivado, vivado_arguments
from sc_neurocore.hdl.assembly import assemble
from sc_neurocore.studio.resource_feedback import (
    PASS,
    SCHEMA_VERSION,
    UNDETERMINED,
    VIOLATION,
    _check,
    overall_verdict,
)

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from sc_neurocore.studio.resource_feedback import FeedbackGraph


ZYNQ_TARGETS = {
    "zynq7:xc7z020clg400-1": ("xc7z020clg400-1", "Slice"),
    "zynq-ultrascale-plus:ZU3EG": ("xczu3eg-sbva484-1-e", "CLB"),
}

_TCL = """set part [lindex $argv 0]
set top [lindex $argv 1]
set period [expr {1000.0 / [lindex $argv 2]}]
read_verilog -sv target.sv
synth_design -top $top -part $part -mode out_of_context -verilog_define SYNTHESIS=1
report_utilization -file vivado_synthesis.txt
set synth_info [open vivado_design.tsv w]
puts $synth_info "part\t[get_property PART [current_design]]"
puts $synth_info "version\t[version -short]"
close $synth_info
set port [get_ports -quiet clk]
if {[llength $port]} {create_clock -name design_clk -period $period $port}
opt_design
place_design
route_design
report_utilization -file vivado_utilization.txt
report_route_status -file vivado_route.txt
set route_info [open vivado_timing.tsv w]
puts $route_info "fully_routed\t[report_route_status -boolean_check ROUTED_FULLY]"
set clock [get_clocks -quiet design_clk]
if {[llength $clock]} {
    set paths [get_timing_paths -quiet -setup -from $clock -to $clock -max_paths 1]
    if {[llength $paths]} {
        set path [lindex $paths 0]
        puts $route_info "slack_ns\t[get_property SLACK $path]"
        puts $route_info "requirement_ns\t[get_property REQUIREMENT $path]"
    }
}
close $route_info
"""

_REPORTS = (
    "vivado_design.tsv",
    "vivado_synthesis.txt",
    "vivado_utilization.txt",
    "vivado_route.txt",
    "vivado_timing.tsv",
)
VIVADO_REPLAY_FILES = ("target.sv", "route.tcl", *_REPORTS)


def _report(reports: Mapping[str, bytes], name: str) -> str:
    """Decode one report the run wrote; an absent report is refused by name."""
    if name not in reports:
        raise ValueError(f"Vivado wrote no {name}")
    return reports[name].decode("utf-8")


def _metadata(text: str, name: str) -> dict[str, str]:
    """Read unique key and value pairs written by the tool script."""
    values: dict[str, str] = {}
    for line in text.splitlines():
        key, value = line.split("\t", 1)
        if not value or key in values:
            raise ValueError(f"incomplete or duplicate field in {name}")
        values[key] = value
    return values


def _resources(text: str, prefix: str) -> dict[str, dict[str, float]]:
    """Read the vendor's resource table with whole counts and half RAM tiles."""
    labels = {f"{prefix} LUTs", f"{prefix} Registers", "Block RAM Tile", "DSPs"}
    resources: dict[str, dict[str, float]] = {}
    for line in text.splitlines():
        fields = [field.strip() for field in line.strip().strip("|").split("|")]
        label = fields[0].rstrip("*").strip()
        if label not in labels:
            continue
        if len(fields) != 6:
            raise ValueError(f"malformed Vivado utilisation row: {label}")
        used, available = float(fields[1]), float(fields[4])
        scale = 2 if label == "Block RAM Tile" else 1
        if not (
            used >= 0
            and available > 0
            and (used * scale).is_integer()
            and (available * scale).is_integer()
        ):
            raise ValueError(f"invalid Vivado utilisation counts: {label}")
        counts = {"used": used, "available": available}
        if resources.setdefault(label, counts) != counts:
            raise ValueError(f"conflicting Vivado utilisation rows: {label}")
    if resources.keys() != labels:
        raise ValueError("Vivado returned incomplete resource counts")
    return resources


def _clock_measurement(values: Mapping[str, str], clock: int) -> dict[str, dict[str, float]]:
    """Describe the internal setup path, when one is present at the requested clock."""
    if "slack_ns" not in values and "requirement_ns" not in values:
        return {}
    slack, requirement = float(values["slack_ns"]), float(values["requirement_ns"])
    effective = requirement - slack
    if (
        not math.isfinite(effective)
        or effective <= 0
        or not math.isclose(requirement, 1000.0 / clock, rel_tol=0.0, abs_tol=0.0005)
    ):
        raise ValueError("Vivado internal path disagrees with the requested clock")
    return {
        "design_clk": {
            "achieved": 1000.0 / effective,
            "constraint": float(clock),
            "slack_ns": slack,
            "requirement_ns": requirement,
        }
    }


def _estimate_check(
    bounds: Mapping[str, Any],
    prefix: str,
    version: str,
    resources: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Compare only the calibrated packed resources for the exact tool and units."""
    if (
        bounds["toolchain"] != f"Vivado {version}"
        or bounds["logic_unit"] != f"{prefix} LUT"
        or bounds["memory_unit"] != "BRAM36 tile"
    ):
        return _check("estimate", UNDETERMINED, "calibration toolchain or resource units differ")
    keys = (
        (f"{prefix} LUTs", "logic_upper_bound"),
        (f"{prefix} Registers", "register_upper_bound"),
        ("Block RAM Tile", "memory_upper_bound"),
        ("DSPs", "dsp_upper_bound"),
    )
    exceeded = [
        f"{name}: {resources[name]['used']} > {bounds[bound]}"
        for name, bound in keys
        if resources[name]["used"] > bounds[bound]
    ]
    return _check("estimate", VIOLATION if exceeded else PASS, exceeded or "within routed bounds")


def _route_measurements(
    reports: Mapping[str, bytes], prefix: str, clock: int
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Read the packed utilisation and clock measurements from a fully routed core."""
    routing = _metadata(_report(reports, "vivado_timing.tsv"), "vivado_timing.tsv")
    if routing["fully_routed"] != "1":
        raise ValueError("Vivado did not report a fully routed core")
    resources = _resources(_report(reports, "vivado_utilization.txt"), prefix)
    return resources, _clock_measurement(routing, clock)


def _record_route(
    result: dict[str, Any],
    reports: Mapping[str, bytes],
    prefix: str,
    version: str,
    clock: int,
) -> None:
    """Judge only complete routing and comparable core resources."""
    checks = result["checks"]
    resources, clocks = _route_measurements(reports, prefix, clock)
    exceeded = [name for name, counts in resources.items() if counts["used"] > counts["available"]]
    checks.append(_check("logic_fits_device", VIOLATION if exceeded else PASS, exceeded))
    timing = clocks["design_clk"]["slack_ns"] >= 0 if clocks else None
    checks.append(
        _check(
            "timing",
            PASS if timing else VIOLATION if timing is False else UNDETERMINED,
            clocks,
        )
    )
    result["place_and_route"] = {
        "success": True,
        "utilisation": resources,
        "fmax": clocks,
        "timing_met": timing,
    }
    result["timing_scope"] = "internal setup paths of the out-of-context core"
    result["core_logic_cells"] = int(resources[f"{prefix} LUTs"]["used"])
    bounds = result["estimate"].get("calibrated_estimate")
    if bounds is None:
        result["estimate_comparison"] = "no calibrated bounds for this graph"
    else:
        comparison = _estimate_check(bounds, prefix, version, resources)
        checks.append(comparison)
        result["estimate_comparison"] = comparison["detail"]
    result["verdict"] = overall_verdict(checks)


def route_result(target: str, clock_mhz: int, estimate: Mapping[str, Any]) -> dict[str, Any]:
    """Return the route result of one Zynq run before Vivado has been asked anything.

    Parameters
    ----------
    target : str
        Zynq target name, a key of ``ZYNQ_TARGETS``.
    clock_mhz : int
        Requested clock.
    estimate : Mapping[str, Any]
        The emitter's resource estimate for the target and clock.

    Returns
    -------
    dict[str, Any]
        Undetermined result with empty ``checks`` and a ``synthesis`` record naming Vivado.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "target": target,
        "device": ZYNQ_TARGETS[target][0],
        "clock_mhz": clock_mhz,
        "estimate": dict(estimate),
        "checks": [],
        "verdict": UNDETERMINED,
        "synthesis": {"target": target, "tool": "vivado"},
    }


def record_vivado_run(
    result: dict[str, Any],
    directory: Path,
    inputs: Mapping[str, bytes],
    run: tuple[str | None, Mapping[str, bytes]] | None,
    *,
    part: str,
    prefix: str,
    clock_mhz: int,
    replay_top: str | None = None,
) -> dict[str, Any]:
    """Record one Vivado run, or its absence, into the route result and the packet directory.

    Parameters
    ----------
    result : dict[str, Any]
        Route result with its ``checks`` list and ``synthesis`` record; completed in place.
    directory : Path
        Packet directory that receives the exact inputs and every report the run wrote.
    inputs : Mapping[str, bytes]
        ``target.sv`` and ``route.tcl`` exactly as Vivado received them.
    run : tuple[str | None, Mapping[str, bytes]] | None
        The runner's failure diagnosis and report bytes, or None when Vivado is not installed.
    part : str
        Device part the run was asked for; the design report must name the same part.
    prefix : str
        Resource-label prefix of the device family (``Slice`` or ``CLB``).
    clock_mhz : int
        Requested clock, which the internal setup path must agree with.
    replay_top : str | None, default=None
        Module given to Vivado when retaining the invocation for packet replay.

    Returns
    -------
    dict[str, Any]
        ``result``: unavailable without Vivado, failed synthesis, or synthesis with the route
        checks, each refusal recorded as an undetermined check.

    Raises
    ------
    ValueError
        If Vivado reports another part, or its run failed.
    """
    checks, synthesis = result["checks"], result["synthesis"]
    if run is None:
        synthesis.update(status="unavailable", reason="Vivado is not installed")
        checks.append(_check("toolchain", UNDETERMINED, synthesis["reason"]))
        return result
    failure, reports = run
    directory.mkdir(parents=True, exist_ok=True)
    result["target_rtl_sha256"] = hashlib.sha256(inputs["target.sv"]).hexdigest()
    result["tool_script_sha256"] = hashlib.sha256(inputs["route.tcl"]).hexdigest()
    for name, content in (*inputs.items(), *reports.items()):
        (directory / name).write_bytes(content)
    try:
        metadata = _metadata(_report(reports, "vivado_design.tsv"), "vivado_design.tsv")
        if metadata["part"] != part:
            raise ValueError("Vivado reported a different part")
        version = metadata["version"]
        _resources(_report(reports, "vivado_synthesis.txt"), prefix)
    except (ValueError, KeyError) as error:
        synthesis.update(status="failed", reason=failure or str(error))
        checks.append(_check("synthesis", UNDETERMINED, synthesis["reason"]))
        return result
    synthesis.update(
        status="completed",
        reason=None,
        version=version,
        report="synthesis/vivado_synthesis.txt",
        report_sha256=hashlib.sha256(reports["vivado_synthesis.txt"]).hexdigest(),
    )
    result["toolchain"] = {"vivado": version}
    try:
        if failure is not None:
            raise ValueError(failure)
        _record_route(result, reports, prefix, version, clock_mhz)
    except (ValueError, KeyError) as error:
        checks.append(_check("place_and_route", UNDETERMINED, str(error)))
        return result
    if replay_top is not None:
        files = {**inputs, **reports}
        if files.keys() == set(VIVADO_REPLAY_FILES):
            result["replay"] = {
                "root": "synthesis",
                "tool": "vivado",
                "arguments": vivado_arguments((part, replay_top, str(clock_mhz))),
                "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
            }
    return result


def route_record_fields(report: Mapping[str, Any]) -> dict[str, Any]:
    """Return the packet route record's fields for one Zynq route result.

    Parameters
    ----------
    report : Mapping[str, Any]
        Route result completed by ``record_vivado_run``.

    Returns
    -------
    dict[str, Any]
        Vivado's ``synthesis`` record, and when Vivado ran, the route script's packet path and
        digest.
    """
    fields: dict[str, Any] = {"synthesis": report["synthesis"]}
    if "tool_script_sha256" in report:
        fields.update(
            tool_script="synthesis/route.tcl", tool_script_sha256=report["tool_script_sha256"]
        )
    return fields


def run_vivado_feedback(
    graph: FeedbackGraph,
    directory: Path,
    target: str,
    *,
    clock_mhz: int,
    timeout_seconds: float,
    retain_inputs: bool = False,
) -> dict[str, Any]:
    """Capture a single synthesis and routing run on the named Zynq part.

    The packet receives the exact tool inputs and the available raw reports.
    Synthesis and routing retain separate outcomes when a later phase fails.
    Packet exports may opt into an invocation record for a complete capture.
    """
    if clock_mhz <= 0 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError("Vivado clock and timeout must be positive and finite")
    part, prefix = ZYNQ_TARGETS[target]
    verilog, estimate = graph.emit_sv_with_report(target, clock_mhz)
    result = route_result(target, clock_mhz, estimate)
    inputs = {
        "target.sv": assemble(verilog, ice40=False),
        "route.tcl": _TCL.encode("utf-8"),
    }
    arguments = (part, graph.name, str(clock_mhz))
    run = run_vivado(inputs, arguments, _REPORTS, timeout_seconds)
    return record_vivado_run(
        result,
        directory,
        inputs,
        run,
        part=part,
        prefix=prefix,
        clock_mhz=clock_mhz,
        replay_top=graph.name if retain_inputs else None,
    )
