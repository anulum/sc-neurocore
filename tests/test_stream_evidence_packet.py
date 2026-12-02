# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evidence for packed and temporal bitstream graphs

"""Exercise the real compiler's bit operators and observation windows through packet export."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.equivalence_check import formal_tools_available
from sc_neurocore.compiler.ir_equivalence import (
    check_graph_equivalence,
    prepare_graph_reference,
)
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from sc_neurocore.compiler.whitebox_taps import StateTap
from sc_neurocore.safety_cert.graph_cosim import prepare_graph_simulation
from tests.test_evidence_packet import TOOL_TIMEOUT_S, require_simulator

_GRAPH = """sc.graph @bit_observation {
  %0 = sc.input "left_bits" : {layout}
  %1 = sc.input "right_bits" : {layout}
  %2 = sc.and %0, %1 : bitstream
  %3 = sc.xor %0, %1 : bitstream
  %4 = sc.popcount %2 : u64
  %5 = sc.decode %3 : rate
  sc.output "intersection" %2
  sc.output "difference" %3
  sc.output "population" %4
  sc.output "decoded" %5
}
"""
_ENCODER = """sc.graph @encoded_window {
  %0 = sc.input "probability" : rate
  %1 = sc.encode %0, length=3, seed=0xACE1 : bitstream<3>
  %2 = sc.popcount %1 : u64
  sc.output "encoded" %1
  sc.output "population" %2
}
"""


@pytest.mark.parametrize(
    ("layout", "lanes", "window"),
    [("vec<i3,2>", 6, 0), ("vec<bitstream<3>,2>", 2, 3), ("bitstream<1>", 1, 1)],
    ids=["packed-signed", "temporal-vector", "one-cycle"],
)
def test_export_stream_evidence(layout: str, lanes: int, window: int, tmp_path: Path) -> None:
    """Bind each exported trace cell to an independent packed or windowed population.

    Parameters
    ----------
    layout : str
        Native integer or temporal bitstream operand type.
    lanes : int
        Number of parallel physical bits on each port.
    window : int
        Rising edges per temporal result, or zero for packed words.
    tmp_path : Path
        Private input and packet paths.
    """
    require_simulator()
    design, packet = tmp_path / "bits.sc", tmp_path / "packet"
    design.write_text(_GRAPH.replace("{layout}", layout), encoding="utf-8")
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
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    rows = json.loads((packet / "cosim" / "stimulus.json").read_bytes())
    actual = json.loads((packet / "cosim" / "rtl_trace.json").read_bytes())
    assert actual == json.loads((packet / "cosim" / "reference_trace.json").read_bytes())
    samples: list[tuple[int, int]] = []
    committed = (0, 0)
    expected = []
    for row in rows:
        left, right = row["inputs"]
        both, either = left & right, left ^ right
        observed = (both.bit_count(), either.bit_count())
        if not window:
            committed = observed
        elif row["rst_n"]:
            samples.append(observed)
            if len(samples) == window:
                committed = tuple(sum(values) for values in zip(*samples, strict=True))
                samples.clear()
        expected.append([both, either, committed[0], 256 * committed[1] // (lanes * (window or 1))])
    assert actual == expected
    assert len({row[2] for row in actual}) > 1
    parameters = json.loads((packet / "parameters.json").read_bytes())
    counted = next(entry for entry in parameters["operations"] if entry["kind"] == "popcount")
    assert counted["parameters"] == {"window_cycles": window, "observations": lanes * (window or 1)}
    assert parameters["inputs"][0].get("window") == (window or None)
    proof = json.loads((packet / "formal" / "graph_equivalence.json").read_bytes())
    solver = "yosys-abc" if window else "yices"
    assert proof["engine"] == ("abc bmc3" if window else "smtbmc yices")
    assert proof["minimum_depth"] == 4 + window
    assert proof["verdict"] == ("PASS" if formal_tools_available(solver) else "UNAVAILABLE")


def test_stream_proof_observes_pre_edge_encoder_and_rejects_changed_result() -> None:
    """The bounded proof reaches encoder-driven windows and detects a planted output bit."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_ENCODER))
    with pytest.raises(ValueError, match="need 8"):
        check_graph_equivalence(artifact.name, artifact.ir_text, artifact.verilog, depth=7)
    proof = check_graph_equivalence(artifact.name, artifact.ir_text, artifact.verilog, depth=8)
    available = formal_tools_available("yosys-abc")
    assert proof.verdict == ("PASS" if available else "UNAVAILABLE")
    assignment = "v2 <= v2_observation_sum;"
    assert artifact.verilog.count(assignment) == 1
    changed = artifact.verilog.replace(assignment, "v2 <= v2_observation_sum ^ 2'd1;", 1)
    result = check_graph_equivalence(artifact.name, artifact.ir_text, changed, depth=8)
    assert result.verdict == ("FAIL" if available else "UNAVAILABLE")


def test_encoder_counter_uses_the_pre_edge_sample(tmp_path: Path) -> None:
    """Check that the exported counter samples the previously registered encoder bit.

    Parameters
    ----------
    tmp_path : Path
        Private graph input and evidence output paths.
    """
    require_simulator()
    design, packet = tmp_path / "encoder.sc", tmp_path / "packet"
    design.write_text(_ENCODER, encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(design),
                "-o",
                str(packet),
                "--cycles",
                "24",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    trace = json.loads((packet / "cosim" / "rtl_trace.json").read_bytes())
    committed = 0
    for index, (_, count) in enumerate(trace):
        if index >= 4 and (index - 1) % 3 == 0:
            committed = sum(encoded for encoded, _ in trace[index - 3 : index])
        assert count == committed
    assert any(trace[index][0] != trace[index - 3][0] for index in range(4, len(trace), 3))


def test_bitwise_reference_refuses_a_changed_window() -> None:
    """Reject mismatched observation windows even though the packed RTL widths match."""
    from sc_neurocore_engine import parse_ir

    graph = parse_ir(_GRAPH.replace("{layout}", "vec<bitstream<3>,2>"))
    artifact = RtlArtifact.emit(graph)
    changed = artifact.ir_text.replace(
        '"right_bits" : vec<bitstream<3>,2>', '"right_bits" : vec<bitstream<4>,2>', 1
    )
    assert changed != artifact.ir_text
    with pytest.raises(ValueError, match="matching bit widths and observation windows"):
        prepare_graph_reference(artifact.name, changed, artifact.verilog)


def test_alternate_encoder_seed_keeps_cosimulation_without_a_proof(tmp_path: Path) -> None:
    """Export an actual non-default encoder trace and disclose why there is no proof."""
    from sc_neurocore_engine import parse_ir

    require_simulator()
    ir = _ENCODER.replace("0xACE1", "0xBEEF")
    graph = parse_ir(ir)
    artifact = RtlArtifact.emit(graph)
    with pytest.raises(
        ValueError, match="sc.encode is outside the library's exact formal parameters"
    ):
        check_graph_equivalence(graph.name, artifact.ir_text, artifact.verilog, depth=12)

    source = tmp_path / "alternate-seed.sc"
    source.write_text(ir, encoding="utf-8")
    base = [
        "evidence-packet",
        "export",
        str(source),
        "--cycles",
        "24",
        "--target",
        "ecp5",
        "--pnr-timeout-seconds",
        str(TOOL_TIMEOUT_S),
    ]
    demanded_proof = tmp_path / "proof-required"
    assert main([*base, "-o", str(demanded_proof), "--equivalence-depth", "12"]) == 1
    assert not demanded_proof.exists()

    packet = tmp_path / "simulation"
    assert main([*base, "-o", str(packet)]) == 0
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    trace = json.loads((packet / "cosim/rtl_trace.json").read_bytes())
    assert trace == json.loads((packet / "cosim/reference_trace.json").read_bytes())
    assert {row[0] for row in trace} == {0, 1}

    proof = json.loads((packet / "formal/graph_equivalence.json").read_bytes())
    assert proof["verdict"] == "UNAVAILABLE" and proof["depth"] is None
    assert "sc.encode" in proof["reason"]
    assert (
        proof["dut_sha256"]
        == hashlib.sha256((packet / "cosim/simulation.sv").read_bytes()).hexdigest()
    )
    assert (
        proof["reference_sha256"]
        == hashlib.sha256((packet / "formal/graph_reference.sv").read_bytes()).hexdigest()
    )
    report = (packet / "evidence.txt").read_text(encoding="utf-8")
    assert "Top-level bounded equivalence: UNAVAILABLE" in report
    assert "matched the Python bit-true reference exactly (every declared output word)" in report


def test_encoder_simulation_refuses_a_zero_seed_in_the_reference() -> None:
    """Refuse a transported IR that replaces a verified seed with the absorbing state."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_ENCODER))
    zero_seed = artifact.ir_text.replace("0xACE1", "0x0000")
    assert zero_seed != artifact.ir_text
    with pytest.raises(ValueError, match="Encode seed must be nonzero"):
        prepare_graph_simulation(replace(artifact, ir_text=zero_seed))


def test_alternate_encoder_seed_rejects_an_extra_simulation_port() -> None:
    """Prevent a proof-only extra port from silently entering a simulation comparison."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_ENCODER.replace("0xACE1", "0xBEEF")))
    extended = artifact.with_proof_transform(
        "whitebox_taps", taps=[StateTap("extra_probe", "encoded", "0")]
    )
    with pytest.raises(ValueError, match="emitted port list differs"):
        prepare_graph_simulation(extended)
