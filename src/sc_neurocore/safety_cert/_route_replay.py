# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integrity of retained FPGA routing evidence

"""Tie the route recipe and raw measurements to verified packet members."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from sc_neurocore.safety_cert._ecp5_route_evidence import (
    ECP5_DEVICE,
    ECP5_REPLAY_FILES,
    ECP5_REPLAY_ROOT,
    ecp5_replay_measurements,
    ecp5_router_arguments,
)
from sc_neurocore.safety_cert._vivado_replay import vivado_replay_problem
from sc_neurocore.safety_cert._vivado_route_evidence import ZYNQ_TARGETS
from sc_neurocore.studio._ice40_route_replay import (
    ICE40_REPLAY_FILES,
    ICE40_REPLAY_ROOT,
    ICE40_SYNTHESIS_FILES,
    router_arguments,
)

ROUTE_REPORT = "synthesis/pnr_report.json"
ICE40_RAW_REPORT = f"{ICE40_REPLAY_ROOT}/report.json"
ECP5_RAW_REPORT = f"{ECP5_REPLAY_ROOT}/route.json"


def _check_raw_report(raw_bytes: bytes, route: object) -> str | None:
    """Match reported use and timing to the measurements nextpnr wrote."""
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "iCE40 replay raw report is not valid JSON"
    if (
        not isinstance(raw, dict)
        or not isinstance(route, dict)
        or route.get("success") is not True
        or (raw.get("fmax") or {}) != route.get("fmax")
        or raw.get("utilization") != route.get("utilisation")
    ):
        return "iCE40 replay raw report does not match the recorded route"
    return None


def _check_ecp5_report(raw_bytes: bytes, report: Mapping[str, Any], clock: int) -> str | None:
    """Compare the packed resources and clock fields used by the ECP5 verdict."""
    mismatch = "ECP5 replay raw report does not match the recorded route"
    try:
        raw = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "ECP5 replay raw report is not valid JSON"
    route = report.get("place_and_route")
    measurements = ecp5_replay_measurements(raw, report.get("estimate"), clock)
    if (
        measurements is None
        or not isinstance(route, dict)
        or route.get("success") is not True
        or (route.get("utilisation"), route.get("fmax")) != measurements
    ):
        return mismatch
    return None


def route_replay_problem(
    report_bytes: bytes | None,
    raw_reports: Mapping[str, bytes],
    manifest: Mapping[str, Mapping[str, Any]],
    graph: object,
    design_ir: bytes,
) -> str | None:
    """Find a replay inconsistency without opening a path from packet metadata."""
    try:
        report = json.loads(report_bytes.decode("utf-8")) if report_bytes is not None else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "place-and-route report is not valid JSON"
    if not isinstance(report, dict):
        return "place-and-route report must contain an object"
    ice40 = {name for name in manifest if name.startswith(f"{ICE40_REPLAY_ROOT}/")}
    ecp5 = {name for name in manifest if name.startswith(f"{ECP5_REPLAY_ROOT}/")}
    if ice40 and ecp5:
        return "packet mixes iCE40 and ECP5 replay members"
    replay = report.get("replay")
    target = report.get("target")
    if "replay" in report and (
        (isinstance(target, str) and target in ZYNQ_TARGETS)
        or (isinstance(replay, dict) and replay.get("tool") == "vivado")
    ):
        if not isinstance(replay, dict):
            return "Vivado replay recipe must contain an object"
        if ice40 or ecp5:
            return "packet mixes Vivado and nextpnr replay members"
        return vivado_replay_problem(report, replay, raw_reports, manifest, graph)
    is_ecp5 = bool(ecp5 or (not ice40 and report.get("target") == "ecp5"))
    label = "ECP5" if is_ecp5 else "iCE40"
    root = ECP5_REPLAY_ROOT if is_ecp5 else ICE40_REPLAY_ROOT
    members = {
        name.removeprefix(f"{root}/"): manifest[name]["sha256"]
        for name in (ecp5 if is_ecp5 else ice40)
    }
    if "replay" not in report:
        return f"{label} replay members have no route recipe" if members else None
    if not isinstance(replay, dict):
        return f"{label} replay recipe must contain an object"
    clock = report.get("clock_mhz")
    scripts = ("synth.ys",) if is_ecp5 else ICE40_SYNTHESIS_FILES
    arguments = ecp5_router_arguments if is_ecp5 else router_arguments
    target = label.lower()
    device = ECP5_DEVICE if is_ecp5 else "UP5K SG48"
    if (
        report.get("target") != target
        or (is_ecp5 and report.get("device") != ECP5_DEVICE)
        or type(clock) is not int
        or clock <= 0
        or replay.get("root") != root
        or replay.get("yosys_scripts") != list(scripts)
        or replay.get("router") != f"nextpnr-{target}"
        or replay.get("arguments") != arguments(clock)
    ):
        return f"{label} replay recipe does not match the {device} route"
    expected = ECP5_REPLAY_FILES if is_ecp5 else ICE40_REPLAY_FILES + ICE40_SYNTHESIS_FILES
    if members.keys() != set(expected):
        return f"{label} replay member set is incomplete or unexpected"
    if replay.get("sha256") != members:
        return f"{label} replay digests do not match the manifest"
    if is_ecp5:
        rtl = manifest.get("synthesis/target.sv")
        if rtl is None or rtl["sha256"] != report.get("target_rtl_sha256"):
            return "ECP5 replay target RTL does not match the manifest"
        return _check_ecp5_report(raw_reports[ECP5_RAW_REPORT], report, clock)
    problem = _ice40_binding_problem(report, design_ir, graph, clock, members["design.v"])
    if problem:
        return problem
    return _check_raw_report(raw_reports[ICE40_RAW_REPORT], report.get("place_and_route"))


def _ice40_binding_problem(
    report: Mapping[str, Any], design_ir: bytes, top: object, clock: int, design_sha256: str
) -> str | None:
    """Recompute the compiler record without executing any packet RTL or scripts."""
    from sc_neurocore.hdl.assembly import ICE40_PART, ICE40_TARGET
    from sc_neurocore.hdl.binding import emit_rtl_bundle

    try:
        from sc_neurocore_engine.ir import parse_ir

        graph = parse_ir(design_ir.decode())
        bundle = emit_rtl_bundle(graph, target=ICE40_TARGET, clock_mhz=clock)
        manifest = json.loads(bundle.manifest)
        estimate = json.dumps(report.get("estimate"), sort_keys=True, allow_nan=False)
    except (ImportError, OSError, ValueError, TypeError, RuntimeError, OverflowError):
        return "iCE40 replay could not reproduce the native RTL bundle"
    if (
        top != graph.name
        or report.get("device") != ICE40_PART
        or report.get("requested_target") != ICE40_TARGET
        or report.get("resolved_target") != ICE40_TARGET
        or report.get("rtl_bundle_sha256") != bundle.sha256
        or estimate != json.dumps(manifest["report"], sort_keys=True, allow_nan=False)
        or design_sha256 != manifest["assembled_sha256"]
    ):
        return "iCE40 replay differs from the native RTL bundle"
    return None
