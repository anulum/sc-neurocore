# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integrity of retained iCE40 routing evidence

"""Tie the route recipe and raw measurements to verified packet members."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from sc_neurocore.studio._ice40_route_replay import (
    ICE40_REPLAY_FILES,
    ICE40_REPLAY_ROOT,
    ICE40_SYNTHESIS_FILES,
    router_arguments,
)

ROUTE_REPORT = "synthesis/pnr_report.json"
ICE40_RAW_REPORT = f"{ICE40_REPLAY_ROOT}/report.json"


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


def ice40_replay_problem(
    report_bytes: bytes | None, raw_bytes: bytes, manifest: Mapping[str, Mapping[str, Any]]
) -> str | None:
    """Find a replay inconsistency without opening a path from packet metadata."""
    prefix = f"{ICE40_REPLAY_ROOT}/"
    members = {
        name.removeprefix(prefix): entry["sha256"]
        for name, entry in manifest.items()
        if name.startswith(prefix)
    }
    try:
        report = json.loads(report_bytes.decode("utf-8")) if report_bytes is not None else {}
    except (UnicodeDecodeError, json.JSONDecodeError):
        return "place-and-route report is not valid JSON"
    if not isinstance(report, dict):
        return "place-and-route report must contain an object"
    if "replay" not in report:
        return "iCE40 replay members have no route recipe" if members else None
    replay = report["replay"]
    if not isinstance(replay, dict):
        return "iCE40 replay recipe must contain an object"
    clock = report.get("clock_mhz")
    if (
        report.get("target") != "ice40"
        or type(clock) is not int
        or clock <= 0
        or replay.get("root") != ICE40_REPLAY_ROOT
        or replay.get("yosys_scripts") != list(ICE40_SYNTHESIS_FILES)
        or replay.get("router") != "nextpnr-ice40"
        or replay.get("arguments") != router_arguments(clock)
    ):
        return "iCE40 replay recipe does not match the UP5K SG48 route"
    if members.keys() != set(ICE40_REPLAY_FILES + ICE40_SYNTHESIS_FILES):
        return "iCE40 replay member set is incomplete or unexpected"
    if replay.get("sha256") != members:
        return "iCE40 replay digests do not match the manifest"
    return _check_raw_report(raw_bytes, report.get("place_and_route"))
