# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Runtime check evidence packets

"""Qualify normal exits and expected native fatals through the packet CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.equivalence_check import formal_tools_available
from sc_neurocore.compiler.ir_equivalence import check_graph_equivalence, prepare_graph_reference
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from sc_neurocore.safety_cert._graph_runtime_checks import PHASE_TAG, match_termination
from sc_neurocore.safety_cert.dense_cosim import CosimError
from sc_neurocore.safety_cert.graph_cosim import cosimulate_graph
from tests.engine_requirement import require_engine
from tests.test_evidence_packet import TOOL_TIMEOUT_S, require_simulator
from tests.test_graph_evidence_packet import replay_graph_packet

require_engine()

_PASS = """sc.graph @checked_passthrough {
  %0 = sc.input "enabled" : bool
  %1 = sc.input "sample" : i5
  %2 = sc.constant 1 : bool
  %3 = sc.constant 0 : bool
  %4 = sc.check overflow, %2, enable=%0
  %5 = sc.check domain, %3, enable=%3
  sc.output "sample_out" %1
}
"""
_BEFORE_EDGE = """sc.graph @checked_input {
  %0 = sc.input "valid" : bool
  %1 = sc.input "enabled" : bool
  %2 = sc.input "sample" : i5
  %3 = sc.check overflow, %0, enable=%1
  sc.output "sample_out" %2
}
"""
_AFTER_EDGE = """sc.graph @checked_register {
  %0 = sc.constant 1 : bool
  %1 = sc.constant 0 : bool
  %2 = sc.state %0 : bool
  %3 = sc.store %2, %1, enable=none
  %4 = sc.check domain, %2, enable=none
  sc.output "state_valid" %2
}
"""
_EFFECT_ONLY = """sc.graph @checked_effect {
  %0 = sc.constant 0 : bool
  %1 = sc.check overflow, %0, enable=none
  %2 = sc.check domain, %0, enable=none
}
"""
_EFFECT_ONLY_PASS = _EFFECT_ONLY.replace("constant 0", "constant 1")


@pytest.mark.parametrize(
    ("source", "cycles", "phase", "kinds"),
    [
        (_PASS, 9, None, ()),
        (_BEFORE_EDGE, 2, "before_edge", ("overflow",)),
        (_AFTER_EDGE, 2, "after_edge", ("domain",)),
        (_EFFECT_ONLY, 0, "before_edge", ("overflow", "domain")),
        (_EFFECT_ONLY_PASS, 9, None, ()),
    ],
    ids=["complete", "before-edge", "after-edge", "effect-only-fail", "effect-only-pass"],
)
def test_check_packet_matches_the_actual_termination(
    source: str, cycles: int, phase: str | None, kinds: tuple[str, ...], tmp_path: Path
) -> None:
    """Verify the data prefix, exit status, exact phase and bounded proof scope."""
    require_simulator()
    design, packet = tmp_path / "checked.sc", tmp_path / "packet"
    design.write_text(source, encoding="utf-8")
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(design),
                "-o",
                str(packet),
                "--target",
                "ice40" if source in {_EFFECT_ONLY, _EFFECT_ONLY_PASS} else "ecp5",
                "--cycles",
                "9",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    verdict = json.loads((packet / "cosim/verdict.json").read_bytes())
    assert verdict["verdict"] == "AGREE"
    assert verdict["rtl_rows"] == verdict["reference_rows"] == cycles
    checks = verdict["runtime_checks"]
    expected, observed = checks["expected_failure"], checks["observed_failure"]
    proof = json.loads((packet / "formal/graph_equivalence.json").read_bytes())
    assert proof["scope"] == "synthesized_outputs"
    assert proof["dut_sha256"] == verdict["simulation_source_sha256"]
    assert proof["simulation_runtime_checks"] == checks["declared"]
    if source in {_EFFECT_ONLY, _EFFECT_ONLY_PASS}:
        assert proof["verdict"] == "UNAVAILABLE"
        assert "no synthesised data output" in proof["reason"]
    else:
        assert proof["verdict"] == ("PASS" if formal_tools_available("yices") else "UNAVAILABLE")
    if phase is None:
        assert checks["exit_status"] == 0
        assert expected is observed is None
    else:
        assert checks["exit_status"] == 1
        assert observed["cycle"] == expected["cycle"] == cycles
        assert observed["phase"] == expected["phase"] == phase
        assert observed["kinds"] and set(observed["kinds"]).issubset(kinds)
        assert tuple(check["kind"] for check in expected["checks"]) == kinds
        message = (packet / "evidence.txt").read_text(encoding="utf-8")
        assert "Matched runtime termination" in message
        assert f"after {cycles} complete cycles" in message
    trace = json.loads((packet / "cosim/rtl_trace.json").read_bytes())
    stimulus = json.loads((packet / "cosim/stimulus.json").read_bytes())
    if source == _AFTER_EDGE:
        assert trace == [[1], [1]]
    elif source in {_EFFECT_ONLY, _EFFECT_ONLY_PASS}:
        assert trace == [[] for _ in range(cycles)]
    else:
        index = 1 if source == _PASS else 2
        assert trace == [[row["inputs"][index]] for row in stimulus[:cycles]]
    replayed = replay_graph_packet(packet, tmp_path / "replay")
    assert replayed.returncode == checks["exit_status"]
    if phase is not None:
        marks = [line for line in replayed.stdout.splitlines() if line.startswith(PHASE_TAG)]
        assert marks[-1] == f"{PHASE_TAG} {cycles} {phase}"
        diagnostics = {
            "overflow": "SCIR overflow",
            "domain": "SCIR arithmetic domain",
        }
        observed_kinds = {
            kind
            for kind, diagnostic in diagnostics.items()
            if any(
                line.startswith("FATAL:") and line.endswith(diagnostic)
                for line in replayed.stdout.splitlines()
            )
        }
        assert observed_kinds == set(observed["kinds"])
    metadata = json.loads((packet / "parameters.json").read_bytes())
    assert len(metadata["runtime_checks"]) == checks["declared"]
    if source == _BEFORE_EDGE:
        record = packet / "cosim/verdict.json"
        verdict["runtime_checks"]["observed_failure"]["cycle"] = 3
        record.write_text(json.dumps(verdict), encoding="utf-8")
        assert main(["evidence-packet", "verify", str(packet)]) == 1


@pytest.mark.parametrize(
    ("source", "old", "new", "diagnostic"),
    [
        (
            _BEFORE_EDGE,
            'if (enabled && !valid) $fatal(1, "SCIR overflow");',
            'if (1\'b0) $fatal(1, "SCIR overflow");',
            "missing graph runtime failure",
        ),
        (_BEFORE_EDGE, "SCIR overflow", "SCIR arithmetic domain", "runtime failure differs"),
        (_AFTER_EDGE, "if (1'b1 && !v2)", "if (1'b1 && v2)", "runtime failure differs"),
        (_BEFORE_EDGE, "SCIR overflow", "unknown exception", "unrecognised or unmarked"),
        (
            _PASS,
            "if (enabled && !c2)",
            "if (enabled && c2)",
            "unexpected graph runtime termination",
        ),
    ],
    ids=["removed", "wrong-kind", "wrong-phase", "unrecognized-kind", "unexpected-failure"],
)
def test_mutated_runtime_effect_cannot_borrow_output_agreement(
    source: str, old: str, new: str, diagnostic: str
) -> None:
    """Refuse actual simulator exits that disagree while retained data words match."""
    from sc_neurocore_engine import parse_ir

    require_simulator()
    artifact = RtlArtifact.emit(parse_ir(source))
    model = prepare_graph_reference(artifact.name, artifact.ir_text, artifact.verilog)
    assert artifact.verilog.count(old) == 1
    changed = artifact.verilog.replace(old, new)
    with pytest.raises(CosimError, match=diagnostic):
        cosimulate_graph(artifact.name, model, changed, cycles=9)


@pytest.mark.parametrize(
    ("old", "new", "diagnostic"),
    [
        ("overflow, %0", "unknown, %0", "overflow or domain"),
        ("enable=%1", "switch=%1", "explicit enable"),
        ("enable=%1", "enable=%999", "earlier Boolean"),
        ("overflow, %0", "overflow, %2", "must be Boolean"),
    ],
)
def test_corrupted_runtime_check_has_no_simulation_reference(
    old: str, new: str, diagnostic: str
) -> None:
    """Refuse malformed check kinds and non-Boolean or unavailable controls."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_BEFORE_EDGE))
    assert artifact.ir_text.count(old) == 1
    with pytest.raises(ValueError, match=diagnostic):
        prepare_graph_reference(artifact.name, artifact.ir_text.replace(old, new), artifact.verilog)


def test_synthesis_view_still_checks_every_data_output() -> None:
    """Find a data counterexample under the synthesis view of a checked graph."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_BEFORE_EDGE))
    line = "assign sample_out = sample;"
    assert artifact.verilog.count(line) == 1
    altered = artifact.verilog.replace(line, "assign sample_out = sample ^ 5'd1;")
    proof = check_graph_equivalence(artifact.name, artifact.ir_text, altered, depth=4)
    assert proof.verdict == ("FAIL" if formal_tools_available("yices") else "UNAVAILABLE")
    assert proof.to_json()["scope"] == "synthesized_outputs"


def test_compile_ir_guarantee_names_the_synthesized_scope(tmp_path: Path) -> None:
    """Keep the formal scope explicit at the direct public compilation boundary."""
    source, output = tmp_path / "checked.sc", tmp_path / "compiled"
    source.write_text(_BEFORE_EDGE, encoding="utf-8")
    status = main(["compile-ir", str(source), "-o", str(output), "--equivalence-depth", "4"])
    assert status == (0 if formal_tools_available("yices") else 1)
    (report,) = output.glob("*.guarantees.txt")
    assert "The bounded proof covers synthesised output words." in report.read_text(
        encoding="utf-8"
    )


def test_a_fatal_after_a_later_phase_mark_is_refused() -> None:
    """A simulator that keeps running after one runtime fatal and reports another is refused."""
    output = "\n".join(
        (
            f"{PHASE_TAG} 3 before_edge",
            "FATAL: design.sv:10: SCIR overflow",
            f"{PHASE_TAG} 3 after_edge",
            "FATAL: design.sv:12: SCIR overflow",
        )
    )
    with pytest.raises(CosimError, match="continued after a runtime fatal"):
        match_termination(output, 1, None)
