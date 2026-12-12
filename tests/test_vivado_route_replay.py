# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Vivado routing replay packet tests

"""Verify portable Vivado replay through the evidence-packet CLI."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.safety_cert import _vivado_route_evidence
from sc_neurocore.safety_cert._vivado_route_evidence import (
    ZYNQ_TARGETS,
    _clock_measurement,
    _metadata,
    _resources,
)
from sc_neurocore.safety_cert._vivado_runner import vivado_arguments
from sc_neurocore.safety_cert.evidence_packet import export_evidence_packet

from tests.test_evidence_packet import TOOL_TIMEOUT_S, read_json, require_simulator
from tests.test_formal_replay_integrity import _bind_route_report, _rebind
from tests.test_ir_equivalence import _COMPOSED_DENSE, _DUAL_ENCODER
from tests.test_vivado_route_evidence import ZU3EG, ZYNQ7, _case

_ROUTE = "synthesis/pnr_report.json"


@pytest.fixture(scope="module", params=[ZYNQ7, ZU3EG], ids=["zynq7", "zu3eg"])
def vivado_packet(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export one independently referenced graph for each Vivado target."""
    from sc_neurocore.cli import main
    from tests.engine_requirement import require_engine

    require_engine()
    require_simulator()
    root = tmp_path_factory.mktemp("vivado-export")
    design, packet = root / "dual_encoder.sc", root / "packet"
    design.write_text(_DUAL_ENCODER, encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(design),
                "-o",
                str(packet),
                "--cycles",
                "20",
                "--target",
                request.param,
                "--clock-mhz",
                "12",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    return packet


def test_a_transferred_vivado_packet_reproduces_the_measured_route(
    vivado_packet: Path, tmp_path: Path
) -> None:
    """Run only the transferred RTL and Tcl with the recorded command and compare measurements."""
    from sc_neurocore.cli import main

    expected = read_json(vivado_packet / "manifest.json")["manifest_sha256"]
    transfer = tmp_path / "transfer"
    shutil.copytree(vivado_packet, transfer)
    assert (
        main(["evidence-packet", "verify", str(transfer), "--expected-manifest-sha256", expected])
        == 0
    )
    if shutil.which("vivado") is None:
        synthesis = read_json(transfer / "synthesis/synthesis.json")
        assert synthesis["place_and_route"]["status"] == "unavailable"
        assert not (transfer / _ROUTE).exists()
        return
    report = read_json(transfer / _ROUTE)
    recipe = report["replay"]
    original = transfer / recipe["root"]
    work = tmp_path / "replay"
    work.mkdir()
    for name in ("target.sv", "route.tcl"):
        copied = shutil.copyfile(original / name, work / name)
        assert hashlib.sha256(copied.read_bytes()).hexdigest() == recipe["sha256"][name]
    subprocess.run(
        [recipe["tool"], *recipe["arguments"]],
        cwd=work,
        check=True,
        capture_output=True,
        timeout=TOOL_TIMEOUT_S,
    )
    part, prefix = ZYNQ_TARGETS[report["target"]]
    design = _metadata((work / "vivado_design.tsv").read_text(encoding="utf-8"), "design")
    timing = _metadata((work / "vivado_timing.tsv").read_text(encoding="utf-8"), "timing")
    measured = _resources((work / "vivado_utilization.txt").read_text(encoding="utf-8"), prefix)
    assert design == {"part": part, "version": report["synthesis"]["version"]}
    assert timing["fully_routed"] == "1"
    assert _clock_measurement(timing, 12) == report["place_and_route"]["fmax"]
    assert float(timing["requirement_ns"]) == pytest.approx(1000.0 / 12, abs=0.0005)
    assert measured == report["place_and_route"]["utilisation"]


@pytest.fixture(scope="module", params=["zynq7_100mhz", "zu3eg_12mhz"])
def recorded_vivado_packet(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """Export a complete packet for the graph that produced each recorded Vivado run.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Recorded part and clock selected by the test.
    tmp_path_factory : pytest.TempPathFactory
        Provides a separate directory for each capture.

    Returns
    -------
    Path
        Verified inputs and exported evidence shared by the tamper tests.
    """
    capture, inputs, reports = _case(request.param)
    directory = tmp_path_factory.mktemp("recorded-vivado-packet")
    _write_recorded_vivado_packet(directory, capture, inputs, reports)
    return directory


def _write_recorded_vivado_packet(
    directory: Path, capture: dict[str, Any], inputs: dict[str, bytes], reports: dict[str, bytes]
) -> None:
    """Replay the external process output only for the exact recorded inputs and command."""
    require_simulator()

    def recorded_run(
        generated: Mapping[str, bytes],
        arguments: Sequence[str],
        requested: Sequence[str],
        timeout_seconds: float,
    ) -> tuple[None, dict[str, bytes]]:
        """Return the captured reports at the Vivado process boundary."""
        assert timeout_seconds == TOOL_TIMEOUT_S
        assert generated == inputs
        for name, data in generated.items():
            assert hashlib.sha256(data).hexdigest() == capture["files"][name]["recorded"]["sha256"]
        assert ["vivado", *vivado_arguments(arguments)] == capture["command"]
        assert capture["exit_status"] == 0 and not capture["timed_out"]
        assert reports.keys() <= set(requested)
        for name, data in reports.items():
            assert hashlib.sha256(data).hexdigest() == capture["files"][name]["sha256"]
        return None, reports

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_vivado_route_evidence, "run_vivado", recorded_run)
        packet = export_evidence_packet(
            _COMPOSED_DENSE,
            directory,
            cycles=20,
            equivalence_depth=6,
            synthesis_target=capture["target"],
            clock_mhz=capture["clock_mhz"],
            pnr_timeout_s=TOOL_TIMEOUT_S,
        )
    assert packet.cosim_agrees


def test_recorded_vivado_replay_verifies_without_running_tools(
    recorded_vivado_packet: Path,
) -> None:
    """Verify both captures with their original recipe and measurements at the public CLI.

    Parameters
    ----------
    recorded_vivado_packet : Path
        Complete export with one of the two recorded Zynq routes.
    """
    from sc_neurocore.cli import main

    assert read_json(recorded_vivado_packet / _ROUTE)["replay"]["tool"] == "vivado"
    expected = read_json(recorded_vivado_packet / "manifest.json")["manifest_sha256"]
    assert (
        main(
            [
                "evidence-packet",
                "verify",
                str(recorded_vivado_packet),
                "--expected-manifest-sha256",
                expected,
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("replay",), None, "recipe must contain an object"),
        (("target",), "artix7", "requires a supported Zynq target"),
        (("device",), "xc7a35tcpg236-1", "recipe does not match"),
        (("clock_mhz",), True, "recipe does not match"),
        (("replay", "tool"), "yosys", "recipe does not match"),
        (("replay", "root"), "/var/tmp", "recipe does not match"),
        (("replay", "arguments", -2), "another_top", "recipe does not match"),
        (("replay", "sha256", "route.tcl"), "0" * 64, "digests do not match"),
        (("target_rtl_sha256",), "0" * 64, "do not match the recorded inputs"),
        (("tool_script_sha256",), "0" * 64, "do not match the recorded inputs"),
        (("synthesis",), [], "does not match the recorded synthesis"),
        (("synthesis", "tool"), "yosys", "does not match the recorded synthesis"),
        (("toolchain", "vivado"), "0.0", "does not match the recorded part and tool version"),
        (("place_and_route", "success"), False, "do not match the recorded route"),
        (("place_and_route", "fmax"), {}, "do not match the recorded route"),
        (("place_and_route", "utilisation"), {}, "do not match the recorded route"),
        (("place_and_route", "timing_met"), None, "do not match the recorded route"),
        (("core_logic_cells",), 0, "do not match the recorded route"),
    ],
)
def test_rehashed_vivado_summary_must_match_the_capture(
    recorded_vivado_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    path: tuple[str | int, ...],
    value: object,
    message: str,
) -> None:
    """Refuse a rehashed packet when its recipe or reported summary changed."""
    from sc_neurocore.cli import main

    copy = tmp_path / "packet"
    shutil.copytree(recorded_vivado_packet, copy)
    report = read_json(copy / _ROUTE)
    current = report
    for key in path[:-1]:
        current = current[key]
    current[path[-1]] = value
    (copy / _ROUTE).write_text(json.dumps(report), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert message in capsys.readouterr().out


@pytest.mark.parametrize(
    ("filename", "transform", "message"),
    [
        ("vivado_route.txt", None, "member set is incomplete"),
        ("vivado_timing.tsv", b"fully_routed\t0\n", "contain incomplete or invalid measurements"),
        ("vivado_timing.tsv", b"fully_routed\t1\n", "do not match the recorded route"),
        ("vivado_synthesis.txt", b"missing rows\n", "contain incomplete or invalid measurements"),
        (
            "vivado_design.tsv",
            b"part\twrong_part\nversion\t2025.2\n",
            "does not match the recorded part and tool version",
        ),
    ],
)
def test_rebound_vivado_reports_must_support_the_claimed_route(
    recorded_vivado_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    filename: str,
    transform: bytes | None,
    message: str,
) -> None:
    """Refuse inconsistent reports even when both digest records match the edited bytes."""
    from sc_neurocore.cli import main

    copy = tmp_path / "packet"
    shutil.copytree(recorded_vivado_packet, copy)
    member = copy / "synthesis" / filename
    report = read_json(copy / _ROUTE)
    if transform is None:
        member.unlink()
        report["replay"]["sha256"].pop(filename)
    else:
        member.write_bytes(transform)
        digest = hashlib.sha256(transform).hexdigest()
        report["replay"]["sha256"][filename] = digest
        if filename == "vivado_synthesis.txt":
            report["synthesis"]["report_sha256"] = digest
    (copy / _ROUTE).write_text(json.dumps(report), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert message in capsys.readouterr().out


def test_earlier_vivado_packets_verify_without_a_replay_recipe(
    recorded_vivado_packet: Path, tmp_path: Path
) -> None:
    """Verify a legacy packet that retained the route inputs and reports without a recipe.

    Parameters
    ----------
    recorded_vivado_packet : Path
        Complete export containing the route report to convert.
    tmp_path : Path
        Isolated directory for the legacy copy.
    """
    from sc_neurocore.cli import main

    copy = tmp_path / "packet"
    shutil.copytree(recorded_vivado_packet, copy)
    report = read_json(copy / _ROUTE)
    report.pop("replay")
    (copy / _ROUTE).write_text(json.dumps(report), encoding="utf-8")
    _bind_route_report(copy)
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 0


def test_vivado_and_nextpnr_replay_members_cannot_be_mixed(
    recorded_vivado_packet: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A verified Vivado invocation cannot account for members from another routing flow."""
    from sc_neurocore.cli import main

    copy = tmp_path / "packet"
    shutil.copytree(recorded_vivado_packet, copy)
    foreign = "synthesis/ice40_replay/report.json"
    (copy / foreign).parent.mkdir()
    shutil.copyfile(copy / _ROUTE, copy / foreign)
    manifest_path = copy / "manifest.json"
    manifest = read_json(manifest_path)
    manifest["members"].append(
        {"path": foreign, "description": "A report from another routing flow", "category": "report"}
    )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    digest = _rebind(copy)
    assert main(["evidence-packet", "verify", str(copy), "--expected-manifest-sha256", digest]) == 1
    assert "packet mixes Vivado and nextpnr replay members" in capsys.readouterr().out


def test_an_incomplete_vivado_capture_cannot_offer_replay(tmp_path: Path) -> None:
    """Report available tool results even when a required replay file was lost."""
    from sc_neurocore.cli import main

    capture, inputs, reports = _case("zu3eg_12mhz")
    reports.pop("vivado_route.txt")
    _write_recorded_vivado_packet(tmp_path, capture, inputs, reports)
    expected = read_json(tmp_path / "manifest.json")["manifest_sha256"]
    assert (
        main(["evidence-packet", "verify", str(tmp_path), "--expected-manifest-sha256", expected])
        == 0
    )
    result = read_json(tmp_path / _ROUTE)
    assert result["place_and_route"]["success"] is True
    assert "replay" not in result


def test_vivado_resource_check_keeps_its_standalone_report(tmp_path: Path) -> None:
    """A direct resource check still reports Vivado measurements without a replay recipe."""
    from sc_neurocore.cli import main
    from tests.engine_requirement import require_engine

    require_engine()
    design, output = tmp_path / "dual_encoder.sc", tmp_path / "resources.json"
    design.write_text(_DUAL_ENCODER, encoding="utf-8")
    status = main(
        [
            "resource-check",
            str(design),
            "--target",
            ZYNQ7,
            "--clock-mhz",
            "12",
            "--timeout-seconds",
            str(TOOL_TIMEOUT_S),
            "--output",
            str(output),
        ]
    )
    report = read_json(output)
    if shutil.which("vivado") is None:
        assert status == 2
        assert report["synthesis"]["status"] == "unavailable"
        assert "replay" not in report
        return
    assert status == 0
    assert report["place_and_route"]["success"] is True
    assert report["place_and_route"]["fmax"]["design_clk"]["constraint"] == 12.0
    assert "replay" not in report
    assert "report" not in report["synthesis"]
