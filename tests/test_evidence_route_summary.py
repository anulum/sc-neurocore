# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Agreement of compiler packet routing summaries

"""Verify the synthesis and human-readable claims against real route evidence."""

from __future__ import annotations

import json
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.cli import main
from tests.test_evidence_packet import (
    TOOL_TIMEOUT_S,
    read_json,
    require_place_and_route,
    require_simulator,
)
from tests.test_formal_replay_integrity import _bind_route_report, _rebind
from tests.test_ice40_route_replay import routed_packet as routed_packet
from tests.test_ir_equivalence import _DUAL_ENCODER
from tests.test_ir_sv_target_report import _dense

_SYNTHESIS = "synthesis/synthesis.json"
_EVIDENCE = "evidence.json"
_TEXT = "evidence.txt"
_COMPARISON = "synthesis/estimate_vs_real.json"


def _write(path: Path, value: dict[str, Any]) -> None:
    """Write one edited record back to the damaged copy."""
    path.write_text(json.dumps(value), encoding="utf-8")


def _project(packet: Path, synthesis: dict[str, Any], evidence: dict[str, Any]) -> None:
    """Update both stored copies of the synthesis record."""
    evidence["synthesis"] = synthesis
    _write(packet / _SYNTHESIS, synthesis)
    _write(packet / _EVIDENCE, evidence)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ("graph", "evidence summary does not match the recorded synthesis or graph"),
        ("json-only", "evidence summary does not match the recorded synthesis or graph"),
        ("verdict", "packet synthesis or route summary is incomplete or inconsistent"),
        ("completion", "packet synthesis or route summary is incomplete or inconsistent"),
        ("comparison", "packet synthesis or route summary is incomplete or inconsistent"),
        ("missing-text", "required member not listed: evidence.txt"),
        ("non-object", "packet synthesis or route summary is incomplete or inconsistent"),
        ("wrong-router", "packet synthesis or route summary is incomplete or inconsistent"),
        ("unknown-status", "packet synthesis or route summary is incomplete or inconsistent"),
        (
            "unavailable-with-report",
            "packet synthesis or route summary is incomplete or inconsistent",
        ),
        ("missing-route", "route measurements have no synthesis record"),
        ("different-synthesis-target", "routing target does not match the recorded synthesis"),
        ("synthesis-digest", "synthesis report does not match the recorded synthesis"),
        ("text", "evidence summaries do not match the recorded route"),
        ("boundary", "evidence summaries do not match the recorded route"),
    ],
)
def test_rehashed_routing_summary_must_match_the_measurement(
    routed_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
    problem: str,
) -> None:
    """Reject a contradiction even when the edited members match the manifest."""
    packet = tmp_path / "packet"
    shutil.copytree(routed_packet, packet)
    original = read_json(packet / "manifest.json")["manifest_sha256"]
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", original])
        == 0
    )
    synthesis = read_json(packet / _SYNTHESIS)
    evidence = read_json(packet / _EVIDENCE)
    route = synthesis["place_and_route"]
    if change == "json-only":
        evidence["synthesis"]["place_and_route"]["clock_mhz"] *= 2
        _write(packet / _EVIDENCE, evidence)
    elif change == "graph":
        evidence["graph"] = "other_graph"
        _write(packet / _EVIDENCE, evidence)
    elif change == "missing-text":
        (packet / _TEXT).unlink()
    elif change == "non-object":
        (packet / _SYNTHESIS).write_text("[]", encoding="utf-8")
    elif change == "text":
        text = packet / _TEXT
        text.write_text(
            text.read_text().replace("Place and route (ice40,", "Place and route (ecp5,"),
            encoding="utf-8",
        )
    elif change == "boundary":
        boundary = evidence["boundary"]["establishes"]
        index = next(
            i for i, line in enumerate(boundary) if line.startswith("nextpnr-ice40 placed")
        )
        actual = boundary[index]
        boundary[index] = actual.replace("12 MHz", "13 MHz")
        text = packet / _TEXT
        text.write_text(text.read_text().replace(actual, boundary[index]), encoding="utf-8")
        _write(packet / _EVIDENCE, evidence)
    else:
        if change == "verdict":
            route["verdict"] = "violation" if route["verdict"] == "pass" else "pass"
        elif change == "completion":
            route["router_completed"] = False
        elif change == "comparison":
            comparison_path = packet / _COMPARISON
            comparison = read_json(comparison_path)
            comparison["core_logic_cells"] = comparison["core_logic_cells"] + 1
            _write(comparison_path, comparison)
            route["estimate_vs_real_sha256"] = sha256(comparison_path.read_bytes()).hexdigest()
        elif change == "missing-route":
            synthesis.pop("place_and_route")
        elif change == "synthesis-digest":
            synthesis["report_sha256"] = "0" * 64
        elif change == "different-synthesis-target":
            synthesis["target"] = "ecp5"
        elif change == "wrong-router":
            route["tool"] = "vivado"
        elif change == "unavailable-with-report":
            route["status"] = "unavailable"
            route.pop("verdict")
        else:
            route["status"] = "pending"
        _project(packet, synthesis, evidence)
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )
    assert problem in capsys.readouterr().out


def test_older_completed_ice40_packet_uses_the_retained_route(
    routed_packet: Path, tmp_path: Path
) -> None:
    """Verify a completed v1 route whose synthesis summary predates the completion field."""
    packet = tmp_path / "legacy"
    shutil.copytree(routed_packet, packet)
    synthesis = read_json(packet / _SYNTHESIS)
    assert synthesis["place_and_route"].pop("router_completed") is True
    _project(packet, synthesis, read_json(packet / _EVIDENCE))
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 0
    )


def test_over_capacity_ice40_packet_cannot_claim_a_completed_route(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Export an actual UP5K capacity violation and reject a resealed completion claim."""
    require_simulator()
    require_place_and_route()
    design, packet = tmp_path / "dense.sc", tmp_path / "packet"
    design.write_text(_dense(12, 8).to_text(), encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(design),
                "-o",
                str(packet),
                "--cycles",
                "8",
                "--pnr-timeout-seconds",
                str(2 * TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    synthesis, evidence = read_json(packet / _SYNTHESIS), read_json(packet / _EVIDENCE)
    route = synthesis["place_and_route"]
    report = read_json(packet / route["report"])
    assert route["router_completed"] is report["place_and_route"]["success"] is False
    assert route["verdict"] == route["checks"]["logic_fits_device"] == "violation"
    assert report["place_and_route"]["fmax"] is None
    assert report["core_logic_cells"] > 5280
    assert read_json(packet / _COMPARISON)["core_logic_cells"] == report["core_logic_cells"]
    boundary = evidence["boundary"]
    assert not any("placed and routed" in line for line in boundary["establishes"])
    incomplete = next(
        line
        for line in boundary["does_not_establish"]
        if line.startswith("Out-of-context iCE40 routing has no recorded completed route")
    )
    text = packet / _TEXT
    original = text.read_text(encoding="utf-8")
    assert incomplete in original and "Place and route (ice40, 12 MHz): violation" in original
    digest = read_json(packet / "manifest.json")["manifest_sha256"]
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 0
    )

    # The old summary format omitted the field and could establish a route that failed.
    route.pop("router_completed")
    false_claim = (
        "nextpnr-ice40 placed and routed the design out of context, in a five-pin "
        "shift-register harness, for the ice40 target at 12 MHz with resource-feedback "
        "verdict violation (io_fits_package violation, logic_fits_device violation); "
        "the routed figures and the engine's static estimate set against them are in "
        "synthesis/pnr_report.json and synthesis/estimate_vs_real.json."
    )
    boundary["does_not_establish"].remove(incomplete)
    boundary["establishes"].append(false_claim)
    heading = "\nThis packet does not establish:\n"
    established, limitations = original.split(heading)
    text.write_text(
        established.rstrip()
        + f"\n- {false_claim}\n"
        + heading
        + limitations.replace(f"- {incomplete}\n", ""),
        encoding="utf-8",
    )
    _project(packet, synthesis, evidence)
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )
    assert "evidence summaries do not match the recorded route" in capsys.readouterr().out

    report["place_and_route"]["success"] = 0
    _write(packet / route["report"], report)
    _bind_route_report(packet)
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )
    assert (
        "packet synthesis or route summary is incomplete or inconsistent" in capsys.readouterr().out
    )


def test_an_unavailable_route_still_has_a_verifiable_summary(tmp_path: Path) -> None:
    """Runtime evidence still verifies when the selected FPGA has no router."""
    from tests.engine_requirement import require_engine

    require_engine()
    require_simulator()
    design, packet = tmp_path / "encoder.sc", tmp_path / "packet"
    design.write_text(_DUAL_ENCODER, encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(design),
                "-o",
                str(packet),
                "--target",
                "gowin",
                "--cycles",
                "20",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert read_json(packet / _SYNTHESIS)["place_and_route"]["status"] == "unavailable"
    assert not (packet / "synthesis/pnr_report.json").exists()
    assert main(["evidence-packet", "verify", str(packet)]) == 0

    synthesis = read_json(packet / _SYNTHESIS)
    evidence = read_json(packet / _EVIDENCE)
    synthesis.pop("place_and_route")
    evidence["boundary"]["does_not_establish"] = [
        sentence
        for sentence in evidence["boundary"]["does_not_establish"]
        if not sentence.startswith("No place and route:")
    ]
    _project(packet, synthesis, evidence)
    text = packet / _TEXT
    text.write_text(
        "\n".join(
            line
            for line in text.read_text(encoding="utf-8").splitlines()
            if not line.startswith(("Place and route (", "- No place and route:"))
        )
        + "\n",
        encoding="utf-8",
    )
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 0
    )

    previous = text.read_text(encoding="utf-8")
    absence = "No place and route: none was run for this packet."
    evidence["boundary"]["does_not_establish"].append(absence)
    _project(packet, synthesis, evidence)
    text.write_text(previous + f"- {absence}\n", encoding="utf-8")
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 0
    )

    evidence["boundary"]["establishes"].append("Vivado routed an unrelated core.")
    _project(packet, synthesis, evidence)
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )

    evidence["boundary"]["establishes"].pop()
    _project(packet, synthesis, evidence)
    text.write_text(previous + "Place and route (ice40, 12 MHz): pass\n", encoding="utf-8")
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )

    text.write_text(previous, encoding="utf-8")
    evidence["boundary"]["does_not_establish"].append("No place and route: unknown reason.")
    _project(packet, synthesis, evidence)
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )


def test_route_success_does_not_add_a_runtime_check_boundary(routed_packet: Path) -> None:
    """A routed graph without runtime checks retains its co-simulation boundary."""
    summary = read_json(routed_packet / _EVIDENCE)
    assert summary["cosim"].get("runtime_checks") is None
    assert all(
        not sentence.startswith("Runtime check evidence covers")
        for sentence in summary["boundary"]["does_not_establish"]
    )


def test_direct_ecp5_resource_check_reports_the_route_without_a_replay_recipe(
    tmp_path: Path,
) -> None:
    """Keep measured resource feedback when the caller has no packet to replay."""
    from tests.engine_requirement import require_engine

    require_engine()
    design, output = tmp_path / "encoder.sc", tmp_path / "resources.json"
    design.write_text(_DUAL_ENCODER, encoding="utf-8")
    status = main(
        [
            "resource-check",
            str(design),
            "--target",
            "ecp5",
            "--clock-mhz",
            "12",
            "--timeout-seconds",
            str(TOOL_TIMEOUT_S),
            "--output",
            str(output),
        ]
    )
    report = read_json(output)
    assert "replay" not in report
    if report["checks"][0]["name"] == "toolchain":
        assert status == 2 and report["verdict"] == "undetermined"
        assert "place_and_route" not in report
    else:
        assert status == 0 and report["verdict"] == "pass"
        assert report["place_and_route"]["success"] is True
        assert report["place_and_route"]["utilisation"]["TRELLIS_COMB"]["used"] > 0


@pytest.mark.parametrize(
    "change",
    [
        "route-claim",
        "simulation-claim",
        "limitation",
        "formal-limitation",
        "repeated-heading",
        "missing-heading",
        "reordered",
    ],
)
def test_text_keeps_claims_and_limitations_under_their_headings(
    routed_packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], change: str
) -> None:
    """Both report sections must project the ordered JSON claims from a routed packet."""
    packet = tmp_path / "packet"
    shutil.copytree(routed_packet, packet)
    path = packet / _TEXT
    lines = path.read_text(encoding="utf-8").splitlines()
    established = "This packet establishes:"
    limitations = "This packet does not establish:"
    position = lines.index(limitations)
    if change == "repeated-heading":
        lines.insert(lines.index(established), limitations)
    elif change == "missing-heading":
        lines.pop(position)
    elif change == "reordered":
        first = lines.index(established) + 1
        lines[first], lines[first + 1] = lines[first + 1], lines[first]
    else:
        prefixes = {
            "route-claim": "- nextpnr-ice40 placed",
            "simulation-claim": "- Simulated by Icarus",
            "limitation": "- No measured power",
            "formal-limitation": "- Formal results apply",
        }
        selected = next(i for i, line in enumerate(lines) if line.startswith(prefixes[change]))
        line = lines.pop(selected)
        lines.insert(position, line)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )
    assert "evidence.txt guarantee sections do not match evidence.json" in capsys.readouterr().out


def test_route_summary_accepts_windows_line_endings(routed_packet: Path, tmp_path: Path) -> None:
    """Preserve the guarantee boundary when the text uses CRLF separators."""
    packet = tmp_path / "packet"
    shutil.copytree(routed_packet, packet)
    path = packet / _TEXT
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("utf-8"))
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 0
    )


@pytest.mark.parametrize("section", ["establishes", "does_not_establish"])
def test_guarantee_boundary_requires_ordered_lists(
    routed_packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], section: str
) -> None:
    """Refuse JSON objects in place of ordered claims even when their keys match the text."""
    packet = tmp_path / "packet"
    shutil.copytree(routed_packet, packet)
    evidence = read_json(packet / _EVIDENCE)
    boundary = evidence["boundary"]
    boundary[section] = dict.fromkeys(boundary[section])
    _write(packet / _EVIDENCE, evidence)
    digest = _rebind(packet)
    assert (
        main(["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", digest]) == 1
    )
    assert "evidence.json guarantee sections must be ordered lists" in capsys.readouterr().out
