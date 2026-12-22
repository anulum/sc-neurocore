# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Standalone replay of the iCE40 route in an evidence packet

"""Reproduce the mapped harness and measured iCE40 route from transferred inputs."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.studio._ice40_route_replay import (
    ICE40_REPLAY_FILES,
    ICE40_REPLAY_ROOT,
    ICE40_SYNTHESIS_FILES,
    retain_ice40_replay,
    router_arguments,
    synthesis_scripts,
)
from tests.test_evidence_packet import (
    DESIGNS,
    TOOL_TIMEOUT_S,
    dense_text,
    read_json,
    require_place_and_route,
    require_simulator,
)
from tests.test_formal_replay_integrity import _bind_route_report, _rebind

_ROUTE = "synthesis/pnr_report.json"
_REPLAY = "synthesis/ice40_replay"


@pytest.fixture(scope="module")
def routed_packet(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Export a real 2 × 2 Dense graph and its native UP5K route through the CLI."""
    require_simulator()
    require_place_and_route()
    work = tmp_path_factory.mktemp("ice40-route")
    design = work / "dense.sc"
    design.write_text(dense_text(*DESIGNS["2x2"]), encoding="utf-8")
    output = work / "packet"
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(design),
                "-o",
                str(output),
                "--cycles",
                "16",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert read_json(output / _ROUTE)["place_and_route"]["success"] is True
    return output


def test_retained_inputs_are_the_tool_run_byte_for_byte(tmp_path: Path) -> None:
    """Retain every routing input unchanged, with its digest and the commands that used it.

    The step copies files and runs no tool, so it needs none here. A destination that exists
    is refused, and its files stay as they were.
    """
    scratch, output = tmp_path / "run", tmp_path / "packet" / ICE40_REPLAY_ROOT
    scratch.mkdir()
    inputs = {name: f"{name}\r\n\u00b5s\n".encode() for name in ICE40_REPLAY_FILES}
    for name, data in {**inputs, "nextpnr.log": b"not an input"}.items():
        (scratch / name).write_bytes(data)
    scripts = synthesis_scripts("dense_top")

    recipe = retain_ice40_replay(scratch, output, scripts, 24)

    commands = dict(
        zip(ICE40_SYNTHESIS_FILES, (text.encode("utf-8") for text in scripts), strict=True)
    )
    retained = {path.name: path.read_bytes() for path in output.iterdir()}
    assert retained == {**inputs, **commands}
    assert recipe == {
        "root": ICE40_REPLAY_ROOT,
        "yosys_scripts": list(ICE40_SYNTHESIS_FILES),
        "router": "nextpnr-ice40",
        "arguments": router_arguments(24),
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in retained.items()},
    }

    (scratch / "report.json").write_bytes(b"{}")
    with pytest.raises(FileExistsError):
        retain_ice40_replay(scratch, output, scripts, 48)
    assert {path.name: path.read_bytes() for path in output.iterdir()} == retained


@pytest.mark.parametrize("rebuild", [False, True], ids=["original-netlist", "from-target-rtl"])
def test_a_transferred_packet_reproduces_the_measured_route(
    routed_packet: Path, tmp_path: Path, rebuild: bool
) -> None:
    """Run the original router from its retained input and from newly synthesized RTL."""
    expected = read_json(routed_packet / "manifest.json")["manifest_sha256"]
    transfer = tmp_path / "transfer"
    shutil.copytree(routed_packet, transfer)
    assert (
        main(["evidence-packet", "verify", str(transfer), "--expected-manifest-sha256", expected])
        == 0
    )
    recipe = read_json(transfer / _ROUTE)["replay"]
    retained = transfer / recipe["root"]
    work = tmp_path / "route"
    work.mkdir()
    if rebuild:
        for name in ["design.v", "harness.v", "core_stub.v", *recipe["yosys_scripts"]]:
            shutil.copyfile(retained / name, work / name)
        for script in recipe["yosys_scripts"]:
            subprocess.run(
                ["yosys", "-q", "-p", (work / script).read_text(encoding="utf-8")],
                cwd=work,
                capture_output=True,
                check=True,
                timeout=TOOL_TIMEOUT_S,
            )
    else:
        shutil.copyfile(retained / "harness.json", work / "harness.json")
    assert (work / "harness.json").read_bytes() == (retained / "harness.json").read_bytes()
    subprocess.run(
        [recipe["router"], *recipe["arguments"]],
        cwd=work,
        capture_output=True,
        check=True,
        timeout=TOOL_TIMEOUT_S,
    )
    original = read_json(retained / "report.json")
    routed = read_json(work / "report.json")
    assert routed["utilization"] == original["utilization"]
    assert routed["fmax"] == original["fmax"]
    assert original["fmax"]
    assert (work / "harness.asc").stat().st_size > 0


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ("legacy", ""),
        ("no-recipe", "iCE40 replay members have no route recipe"),
        ("missing-route-report", "iCE40 replay members have no route recipe"),
        ("bad-route-json", "place-and-route report is not valid JSON"),
        ("bad-route-object", "place-and-route report must contain an object"),
        ("bad-recipe-object", "iCE40 replay recipe must contain an object"),
        ("changed-provider", "iCE40 replay differs from the native RTL bundle"),
        ("changed-estimate", "iCE40 replay differs from the native RTL bundle"),
        ("missing-binding", "iCE40 replay differs from the native RTL bundle"),
        ("unrepresentable-clock", "iCE40 replay could not reproduce the native RTL bundle"),
        ("wrong-clock", "iCE40 replay recipe does not match"),
        ("wrong-target", "iCE40 replay recipe does not match"),
        ("wrong-path", "iCE40 replay recipe does not match"),
        ("missing-netlist", "iCE40 replay member set is incomplete"),
        ("changed-netlist", "iCE40 replay digests do not match the manifest"),
        ("bad-raw-json", "iCE40 replay raw report is not valid JSON"),
        ("bad-raw-object", "iCE40 replay raw report does not match"),
        ("altered-utilisation", "iCE40 replay raw report does not match"),
        ("altered-timing", "iCE40 replay raw report does not match"),
    ],
)
def test_verification_checks_route_bindings_after_rehashing(
    routed_packet: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    change: str,
    problem: str,
) -> None:
    """Detect disagreement between routing records even with freshly computed hashes."""
    packet = tmp_path / "packet"
    shutil.copytree(routed_packet, packet)
    report = packet / _ROUTE
    route = read_json(report)
    recipe = route["replay"]
    work = packet / _REPLAY
    if change == "legacy":
        route.pop("replay")
        shutil.rmtree(work)
    elif change == "no-recipe":
        route.pop("replay")
    elif change == "bad-route-object":
        route = []
    elif change == "bad-recipe-object":
        route["replay"] = []
    elif change == "changed-provider":
        from sc_neurocore_engine.ir import parse_ir
        from sc_neurocore.hdl.assembly import assemble

        graph = parse_ir((packet / "design.sc").read_text(encoding="utf-8"))
        source, _ = graph.emit_sv_with_report("ice40:UP5K", route["clock_mhz"])
        generic = assemble(source, ice40=False)
        assert generic != (work / "design.v").read_bytes()
        (work / "design.v").write_bytes(generic)
        recipe["sha256"]["design.v"] = hashlib.sha256(generic).hexdigest()
    elif change == "changed-estimate":
        route["estimate"]["device_part"] = "different part"
    elif change == "missing-binding":
        route.pop("rtl_bundle_sha256")
    elif change == "unrepresentable-clock":
        # A consistent recipe for a clock the native emitter cannot represent (2**32 MHz).
        route["clock_mhz"] = 2**32
        recipe["arguments"] = router_arguments(2**32)
    elif change == "wrong-clock":
        route["clock_mhz"] = not route["clock_mhz"]
    elif change == "wrong-target":
        route["target"] = "ecp5"
    elif change == "wrong-path":
        recipe["arguments"] = ["--json", "../harness.json"]
    elif change == "missing-netlist":
        (work / "harness.json").unlink()
    elif change == "changed-netlist":
        netlist = work / "harness.json"
        netlist.write_bytes(netlist.read_bytes() + b"\n")
    elif change in {"bad-raw-json", "bad-raw-object"}:
        raw = b"[" if change == "bad-raw-json" else b"[]"
        (work / "report.json").write_bytes(raw)
        recipe["sha256"]["report.json"] = hashlib.sha256(raw).hexdigest()
    elif change == "altered-utilisation":
        route["place_and_route"]["utilisation"]["ICESTORM_LC"]["used"] += 1
    elif change == "altered-timing":
        next(iter(route["place_and_route"]["fmax"].values()))["achieved"] *= 2
    if change == "missing-route-report":
        report.unlink()
    else:
        report.write_text(
            "[" if change == "bad-route-json" else json.dumps(route), encoding="utf-8"
        )
    if change == "legacy":
        _bind_route_report(packet)
    expected = _rebind(packet)
    status = main(
        ["evidence-packet", "verify", str(packet), "--expected-manifest-sha256", expected]
    )
    assert status == bool(problem)
    if problem:
        assert problem in capsys.readouterr().out


def test_retaining_a_route_does_not_overwrite_prior_evidence(
    routed_packet: Path, tmp_path: Path
) -> None:
    """Preserve the real route files when retention is retried at the same location."""
    report = read_json(routed_packet / _ROUTE)
    recipe = report["replay"]
    original = routed_packet / recipe["root"]
    scripts = [(original / name).read_text(encoding="utf-8") for name in recipe["yosys_scripts"]]
    destination = tmp_path / "retained"
    assert retain_ice40_replay(original, destination, scripts, report["clock_mhz"]) == recipe
    with pytest.raises(FileExistsError):
        retain_ice40_replay(original, destination, [""] * len(scripts), report["clock_mhz"])
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in destination.iterdir()
    } == recipe["sha256"]
