# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Exact evidence for composed compiler graphs

"""Exercise the compiler and the evidence packet against real generated RTL."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.equivalence_check import formal_tools_available
from sc_neurocore.compiler.ir_equivalence import check_graph_equivalence, prepare_graph_reference
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from sc_neurocore.safety_cert._graph_rtl_check import check_graph_rtl
from sc_neurocore.safety_cert.dense_cosim import CosimError
from sc_neurocore.safety_cert.evidence_packet import export_evidence_packet
from sc_neurocore.safety_cert.graph_cosim import cosimulate_graph, prepare_graph_simulation
from tests.test_evidence_packet import TOOL_TIMEOUT_S, require_simulator
from tests.test_ir_equivalence import _COMPOSED, _DCLS, _DUAL_ENCODER, _LIF
from tools.host_limits import time_limit

_DYNAMIC_DCLS = (
    _DCLS.replace("%1 = sc.constant [256, 128, -64]", '%1 = sc.input "weights"')
    .replace("%2 = sc.constant 256", '%2 = sc.input "centre"')
    .replace("%3 = sc.constant 512", '%3 = sc.input "sigma"')
)

_GRAPH_FORWARD = """sc.graph @weighted_neighbours {
  %0 = sc.constant [0.00000762939453125, -0.00000762939453125, 2.0, -3.0, 7.0, 8.0] : vec<fixed<24,16>,6>
  %1 = sc.constant [0.5, 0.5, 0.0, -1.0, 1.0, 0.0, -1.0, -2.0, 0.0] : vec<fixed<24,16>,9>
  %2 = sc.graph_forward %0, adj=%1, nodes=3, features=2 : rate
  sc.output "aggregate" %2
}
"""


def test_export_and_verify_packed_graph_forward(tmp_path: Path) -> None:
    """Prove and simulate the fixed graph across all six signed output lanes.

    Parameters
    ----------
    tmp_path : Path
        Isolates the IR and evidence packet written by the CLI.
    """
    require_simulator()
    graph = tmp_path / "aggregation.sc"
    graph.write_text(_GRAPH_FORWARD, encoding="utf-8")
    packet = tmp_path / "packet"
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(graph),
                "-o",
                str(packet),
                "--cycles",
                "8",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    expected = [65536, -98304, 131071, -196607, 87381, -131072]
    packed = sum((word & 0xFFFFFF) << (24 * lane) for lane, word in enumerate(expected))
    for name in ("reference_trace.json", "rtl_trace.json"):
        data = json.loads((packet / "cosim" / name).read_text(encoding="utf-8"))
        assert data == [[packed]] * 8
    proof = json.loads((packet / "formal" / "graph_equivalence.json").read_text(encoding="utf-8"))
    assert proof["engine"] == "smtbmc yices"
    assert proof["verdict"] == ("PASS" if formal_tools_available("yices") else "UNAVAILABLE")
    _check_graph_proof_replay(packet, tmp_path / "proof")
    assert not json.loads((packet / "formal" / "formal.json").read_text(encoding="utf-8"))["jobs"]


def test_graph_forward_proof_detects_a_changed_aggregate() -> None:
    """Check that the actual combinational miter rejects a flipped output bit."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_GRAPH_FORWARD))
    assignment = "assign aggregate = v2;"
    assert artifact.verilog.count(assignment) == 1
    changed = artifact.verilog.replace(assignment, "assign aggregate = v2 ^ 144'd1;", 1)
    proof = check_graph_equivalence(artifact.name, artifact.ir_text, changed, depth=4)
    expected = "FAIL" if formal_tools_available("yices") else "UNAVAILABLE"
    assert proof.verdict == expected


@pytest.mark.parametrize(
    "dimensions",
    ["nodes=0, features=2", "nodes=3, features=0", "nodes=3, features=3", "nodes=2, features=3"],
)
def test_graph_forward_reference_refuses_changed_dimensions(dimensions: str) -> None:
    """Reject a changed IR claim that cannot describe the emitted matrix operands.

    Parameters
    ----------
    dimensions : str
        Replacement shape in the independent reference's canonical IR input.
    """
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_GRAPH_FORWARD))
    changed = artifact.ir_text.replace("nodes=3, features=2", dimensions, 1)
    with pytest.raises(ValueError, match="constant features and adjacency of the declared shape"):
        prepare_graph_reference(artifact.name, changed, artifact.verilog)


def replay_graph_packet(packet: Path, work: Path) -> subprocess.CompletedProcess[str]:
    """Compile only the two verified members named by the graph replay recipe."""
    verdict = json.loads((packet / "cosim/verdict.json").read_bytes())
    replay = verdict["replay"]
    sources = replay["sources"]
    assert sources == ["cosim/simulation.sv", "cosim/testbench.sv"]
    for name in sources:
        copy = work / name
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(packet / name, copy)
    subprocess.run(
        ["iverilog", "-g2012", "-s", replay["top"], "-o", "replay.vvp", *sources],
        cwd=work,
        check=True,
        capture_output=True,
        text=True,
        timeout=time_limit(30),
    )
    result = subprocess.run(
        ["vvp", "-n", "replay.vvp"],
        cwd=work,
        capture_output=True,
        text=True,
        timeout=time_limit(30),
    )
    rows = [
        line.split()[1:]
        for line in result.stdout.splitlines()
        if line.startswith("SCN_GRAPH_TRACE ")
    ]
    assert [int(index) for index, *_ in rows] == list(range(verdict["rtl_rows"]))
    assert [[int(word, 16) for word in words] for _, *words in rows] == json.loads(
        (packet / "cosim/rtl_trace.json").read_bytes()
    )
    return result


def _check_graph_proof_replay(packet: Path, work: Path) -> None:
    """Replay the retained bounded check with only its original declared inputs."""
    proof = json.loads((packet / "formal/graph_equivalence.json").read_bytes())
    if proof["verdict"] != "PASS":
        assert "replay" not in proof
        return
    replay = proof["replay"]
    root = packet / replay["root"]
    assert {path.name for path in root.iterdir()} == set(proof["sources_sha256"])
    shutil.copytree(root, work)
    subprocess.run(
        ["sby", "-f", replay["job"]],
        cwd=work / replay["workdir"],
        capture_output=True,
        check=True,
        timeout=TOOL_TIMEOUT_S,
    )
    assert (work / "equiv_miter_bmc/PASS").is_file()


@pytest.mark.parametrize(
    "source", [_DUAL_ENCODER, _LIF, _DCLS, _COMPOSED], ids=["encoder", "lif", "dcls", "composed"]
)
def test_graph_evidence_export_and_verify(source: str, tmp_path: Path) -> None:
    """Export a real graph and tie proof, cycle traces and exact sources to the manifest.

    Parameters
    ----------
    source : str
        Valid canonical graph text for an encoder, LIF, DCLS or composed graph.
    tmp_path : Path
        Owned directory for the compiled graph's packet.
    """
    require_simulator()
    graph = tmp_path / "graph.sc"
    graph.write_text(source, encoding="utf-8")
    packet = tmp_path / "packet"
    args = [
        "evidence-packet",
        "export",
        str(graph),
        "-o",
        str(packet),
        "--cycles",
        "64",
        "--pnr-timeout-seconds",
        str(TOOL_TIMEOUT_S),
    ]
    assert main(args) == 0
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    cosim = json.loads((packet / "cosim" / "verdict.json").read_text(encoding="utf-8"))
    rtl = (packet / "cosim" / "rtl_trace.json").read_bytes()
    assert rtl == (packet / "cosim" / "reference_trace.json").read_bytes()
    assert any(any(row) for row in json.loads(rtl))
    assert (cosim["verdict"], cosim["cycles"], cosim["first_difference"]) == ("AGREE", 64, None)
    assert replay_graph_packet(packet, tmp_path / "replay").returncode == 0
    simulation = (packet / "cosim" / "simulation.sv").read_bytes()
    proof = json.loads((packet / "formal" / "graph_equivalence.json").read_text(encoding="utf-8"))
    assert proof["dut_sha256"] == hashlib.sha256(simulation).hexdigest()
    assert cosim["simulation_source_sha256"] == proof["dut_sha256"]
    assert (
        proof["reference_sha256"]
        == hashlib.sha256((packet / "formal" / "graph_reference.sv").read_bytes()).hexdigest()
    )
    expected_verdict = "PASS" if formal_tools_available("yosys-abc") else "UNAVAILABLE"
    assert proof["verdict"] == expected_verdict
    assert proof["depth"] >= proof["minimum_depth"]
    _check_graph_proof_replay(packet, tmp_path / "proof")
    text = (packet / "evidence.txt").read_text(encoding="utf-8")
    assert f"Top-level bounded equivalence: {expected_verdict}" in text
    assert "every declared output word" in text
    (packet / "cosim" / "rtl_trace.json").write_bytes(rtl + b"\n")
    assert main(["evidence-packet", "verify", str(packet)]) == 1


@pytest.mark.parametrize(
    ("original", "replacement", "expected_error"),
    [
        (
            ".x_value(encode_0_probability)",
            ".x_value(16'hffff)",
            "graph co-simulation differs at cycle",
        ),
        ("assign first = v2;", "assign first = 1'bx;", "invalid graph simulation trace"),
        (
            "assign first = v2;",
            'assign first = v2; initial $display("SCN_GRAPH_TRACE 0 2 0");',
            "invalid graph simulation trace",
        ),
        ("assign first = v2;", "assign first = ;", "Native command"),
        (
            "assign first = v2;",
            "assign first = v2; initial $finish;",
            "graph simulation returned 0 cycles",
        ),
        (
            "assign first = v2;",
            "assign first = (first_dut == 16'h0321) ? ~v2 : v2;",
            "fails bounded equivalence",
        ),
    ],
    ids=[
        "wrong-wire",
        "unknown-word",
        "out-of-width",
        "syntax",
        "truncated",
        "symbolic-counterexample",
    ],
)
def test_graph_check_refuses_a_real_emitted_encoder_wiring_fault(
    original: str,
    replacement: str,
    expected_error: str,
) -> None:
    """Check a fault planted in the actual emitted RTL against the genuine graph reference.

    Parameters
    ----------
    original : str
        Fragment of the actual compiler output that is replaced.
    replacement : str
        Faulty RTL substituted for the original fragment.
    expected_error : str
        Diagnostic of the failed numerical, simulation or formal check.
    """
    from sc_neurocore_engine import parse_ir

    require_simulator()
    if expected_error == "fails bounded equivalence":
        assert formal_tools_available("yosys-abc"), (
            "the planted counterexample needs the formal toolchain (Yosys with yosys-abc)"
        )
    artifact = RtlArtifact.emit(parse_ir(_DUAL_ENCODER))
    reference, proof_limit = prepare_graph_simulation(artifact)
    assert artifact.verilog.count(original) == 1
    faulty = artifact.verilog.replace(original, replacement, 1)
    with pytest.raises(CosimError, match=re.escape(expected_error)):
        check_graph_rtl(
            artifact.name,
            artifact.ir_text,
            faulty,
            reference,
            proof_limit,
            cycles=8,
            equivalence_depth=None,
            formal_timeout_s=time_limit(1800.0),
        )


@pytest.mark.parametrize(
    "source",
    [
        _DYNAMIC_DCLS,
        _DCLS.replace("offsets=[0;1;2]", "offsets=[0;0;0]").replace(
            "@dcls_delay", "@scn_graph_packet_tb"
        ),
        _COMPOSED.replace(
            'sc.output "weighted" %4', 'sc.output "weighted" %4\n  sc.output "passthrough" %0'
        ),
    ],
    ids=["dynamic-dcls", "zero-delay", "structural-output"],
)
def test_bit_true_graph_boundaries(source: str, tmp_path: Path) -> None:
    """Compare real Icarus output words for dynamic, immediate and structural signals.

    Parameters
    ----------
    source : str
        Admitted IR exercising an input-controlled parameter, immediate taps or a raw output.
    tmp_path : Path
        Owns the detached replay and the retained inputs.
    """
    from sc_neurocore_engine import parse_ir

    require_simulator()
    graph = parse_ir(source)
    assert not graph.verify()
    verilog = graph.emit_sv()
    model = prepare_graph_reference(graph.name, graph.to_text(), verilog)
    result = cosimulate_graph(graph.name, model, verilog, cycles=96)
    assert result.verdict()["verdict"] == "AGREE"
    assert result.rtl == result.reference
    assert len(result.rtl) == 96
    assert any(any(row) for row in result.rtl[2:])
    packet = tmp_path / "packet"
    verdict = result.write_members(packet / "cosim")
    assert verdict["replay"]["top"] != graph.name
    if graph.name == "scn_graph_packet_tb":
        assert verdict["replay"]["top"] == "scn_graph_packet_tb_"
    assert replay_graph_packet(packet, tmp_path / "replay").returncode == 0


@pytest.mark.parametrize(
    ("extra_options", "diagnostic"),
    [
        (["--cycles", "3"], "needs at least 4 cycles"),
        (["--equivalence-depth", "4"], "equivalence depth 4 is too short"),
    ],
    ids=["short-simulation", "short-proof"],
)
def test_unobservable_export_writes_nothing(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra_options: list[str],
    diagnostic: str,
) -> None:
    """Refuse an export that cannot observe its graph and leave its directory uncreated.

    Parameters
    ----------
    tmp_path : Path
        Owned graph and destination directory.
    capsys : pytest.CaptureFixture[str]
        Captures the CLI diagnostic.
    extra_options : list[str]
        Public CLI bounds being tested.
    diagnostic : str
        Expected statement of why the graph cannot be observed.
    """
    graph = tmp_path / "encoder.sc"
    graph.write_text(_DUAL_ENCODER, encoding="utf-8")
    packet = tmp_path / "packet"
    args = [
        "evidence-packet",
        "export",
        str(graph),
        "-o",
        str(packet),
        "--pnr-timeout-seconds",
        str(TOOL_TIMEOUT_S),
        *extra_options,
    ]
    assert main(args) == 1
    assert diagnostic in capsys.readouterr().out
    assert not packet.exists()


def test_export_without_a_simulator_on_the_path_writes_nothing(tmp_path: Path) -> None:
    """A real CLI process whose PATH holds no tool refuses the export and creates no packet.

    Parameters
    ----------
    tmp_path : Path
        Owned graph, empty tool directory and prospective packet directory.
    """
    graph = tmp_path / "encoder.sc"
    graph.write_text(_DUAL_ENCODER, encoding="utf-8")
    packet, empty = tmp_path / "packet", tmp_path / "empty"
    empty.mkdir()
    environment = {
        **os.environ,
        "PATH": str(empty),
        "PYTHONPATH": os.pathsep.join(entry for entry in sys.path if entry),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "sc_neurocore.cli",
            "evidence-packet",
            "export",
            str(graph),
            "-o",
            str(packet),
            "--pnr-timeout-seconds",
            str(TOOL_TIMEOUT_S),
        ],
        capture_output=True,
        check=False,
        env=environment,
        text=True,
        timeout=TOOL_TIMEOUT_S,
    )
    assert completed.returncode == 1, completed.stderr
    assert "Icarus Verilog" in completed.stdout
    assert not packet.exists()


def test_cosim_only_export_reports_its_actual_formal_boundary(tmp_path: Path) -> None:
    """Export exact cycle evidence while the real solver's deadline remains unproven.

    Parameters
    ----------
    tmp_path : Path
        Owned evidence packet directory.
    """
    require_simulator()
    packet = tmp_path / "packet"
    exported = export_evidence_packet(
        _DUAL_ENCODER,
        packet,
        cycles=8,
        formal_timeout_s=1e-6,  # expires: require a timed-out proof record
        equivalence_depth=6,
        pnr_timeout_s=TOOL_TIMEOUT_S,
    )
    assert exported.cosim_agrees
    evidence = json.loads((packet / "evidence.json").read_text(encoding="utf-8"))
    proof = evidence["graph_equivalence"]
    assert proof["depth"] == 6
    assert proof["verdict"] in {"INCONCLUSIVE", "UNAVAILABLE"}
    assert proof["reason"]
    assert any(
        "No formal proof of the generated top level" in limitation
        for limitation in evidence["boundary"]["does_not_establish"]
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0


def test_graph_replay_omits_proof_for_an_encoder_outside_formal_parameters(tmp_path: Path) -> None:
    """Retain real simulation evidence without inventing a replay for an unproved graph.

    Parameters
    ----------
    tmp_path : Path
        Owns the encoder sources, evidence packet and detached simulation.
    """
    require_simulator()
    source = _DUAL_ENCODER.replace("seed=0xACE1", "seed=0xBEEF")
    packet = tmp_path / "packet"
    exported = export_evidence_packet(source, packet, cycles=8, pnr_timeout_s=TOOL_TIMEOUT_S)
    assert exported.cosim_agrees
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    proof = json.loads((packet / "formal" / "graph_equivalence.json").read_bytes())
    assert proof["verdict"] == "UNAVAILABLE"
    assert proof["reason"] == "sc.encode is outside the library's exact formal parameters"
    assert "replay" not in proof
    assert not (packet / "formal" / "replay" / "equiv_miter").exists()
    assert replay_graph_packet(packet, tmp_path / "simulation").returncode == 0
    with pytest.raises(ValueError, match="cannot run the requested bounded equivalence"):
        export_evidence_packet(
            source,
            tmp_path / "explicit-proof",
            cycles=8,
            equivalence_depth=5,
            pnr_timeout_s=TOOL_TIMEOUT_S,
        )
