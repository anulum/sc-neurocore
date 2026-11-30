# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for formal-proof transform dispatch

"""Regression coverage for the opt-in compiler proof-transform registry."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

import sc_neurocore.compiler as compiler
from sc_neurocore.cli import main
from sc_neurocore.compiler.equivalence_miter import parse_module_interface
from sc_neurocore.compiler.guarantee_summary import summarize_ir_text, write_guarantee_summary
from sc_neurocore.compiler.operator_abstraction import LiftedSignal, abstract_to_free_inputs
from sc_neurocore.compiler.proof_transforms import (
    PROOF_TRANSFORMS,
    ProofTransformApplication,
    ProofTransformKind,
    RtlArtifact,
    apply_proof_transform,
    get_proof_transform,
    list_proof_transforms,
)
from sc_neurocore.compiler.whitebox_taps import StateTap, expose_state_taps
from tests.engine_requirement import require_engine

require_engine()

from sc_neurocore_engine import parse_ir

_MODULE = """`timescale 1ns/1ps
module foo #(parameter integer W = 8)(
    input wire clk,
    input wire signed [W-1:0] a,
    input wire signed [W-1:0] b,
    output reg signed [W-1:0] y
);
    reg signed [W-1:0] state;
    wire signed [2*W-1:0] prod;
    wire signed [W-1:0] scaled;
    assign prod = a * b;
    assign scaled = prod >>> 2;
    always @(posedge clk) begin state <= scaled; y <= state; end
endmodule
"""

_LIF_GRAPH = """sc.graph @lif {
  %0 = sc.input "i" : i16
  %1 = sc.input "leak" : i16
  %2 = sc.input "gain" : i16
  %3 = sc.input "noise" : i16
  %4 = sc.lif_step %0, leak=%1, gain=%2, noise=%3, dw=16, frac=8, vr=0, reset=0, vt=256, rp=2 : (bool, fixed<16,8>)
  sc.output "spike" %4
}
"""

_MULTIPLY_GRAPH = """sc.graph @multiply {
  %0 = sc.input "a" : i16
  %1 = sc.input "b" : i16
  %2 = sc.word mul %0, %1 : i16
  sc.output "product" %2
}
"""


@pytest.mark.parametrize(
    ("name", "graph", "inputs", "output"),
    [
        ("lif", _LIF_GRAPH, ("i", "leak", "gain", "noise"), "spike"),
        ("multiply", _MULTIPLY_GRAPH, ("a", "b"), "product"),
    ],
    ids=("lif", "multiply"),
)
def test_production_cli_preserves_declared_ports(
    tmp_path: Path, name: str, graph: str, inputs: tuple[str, ...], output: str
) -> None:
    """Ordinary compilation keeps the declared interface without proof taps or free inputs."""
    source = tmp_path / f"{name}.ir"
    source.write_text(graph, encoding="utf-8")
    assert main(["compile-ir", str(source), "--output", str(tmp_path)]) == 0

    rtl = (tmp_path / f"{name}.sv").read_text(encoding="utf-8")
    ports = [(port.name, port.direction) for port in parse_module_interface(rtl, name)]
    expected = {port: "input" for port in ("clk", "rst_n", *inputs)}
    expected[output] = "output"
    assert sorted(ports) == sorted(expected.items())

    summary = json.loads((tmp_path / f"{name}.guarantees.json").read_bytes())
    assert summary["proof_transforms"] == []
    assert summary["sv_sha256"] == sha256(rtl.encode("utf-8")).hexdigest()
    summary_text = (tmp_path / f"{name}.guarantees.txt").read_text(encoding="utf-8")
    assert "Proof transforms: none" in summary_text


@pytest.mark.parametrize(
    ("ir", "kind", "taps", "signals", "port"),
    [
        (_LIF_GRAPH, "whitebox_taps", [StateTap("probe", "v4_v_out", "15", True)], None, "probe"),
        (
            _MULTIPLY_GRAPH,
            "operator_abstraction",
            None,
            [LiftedSignal("v2", "free_product", "15", True)],
            "free_product",
        ),
    ],
    ids=("whitebox", "abstraction"),
)
def test_explicit_application_identifies_the_written_rtl(
    tmp_path: Path,
    ir: str,
    kind: ProofTransformKind,
    taps: list[StateTap] | None,
    signals: list[LiftedSignal] | None,
    port: str,
) -> None:
    """Report a selected transform with exact input and output hashes."""
    graph = parse_ir(ir)
    ordinary = RtlArtifact.emit(graph)
    artifact = ordinary.with_proof_transform(kind, taps=taps, signals=signals)
    assert port in {item.name for item in parse_module_interface(artifact.verilog, graph.name)}

    path = tmp_path / f"{graph.name}.sv"
    path.write_bytes(artifact.verilog.encode("utf-8"))
    json_path, text_path = write_guarantee_summary(graph, path, verilog=artifact)
    summary = json.loads(json_path.read_bytes())
    assert summary["proof_transforms"] == [
        {
            "kind": kind,
            "input_sv_sha256": sha256(ordinary.verilog.encode("utf-8")).hexdigest(),
            "output_sv_sha256": sha256(path.read_bytes()).hexdigest(),
        },
    ]
    assert summary["sv_sha256"] == sha256(path.read_bytes()).hexdigest()
    assert f"Proof transforms: {kind}" in text_path.read_text(encoding="utf-8")

    json_path, text_path = write_guarantee_summary(graph, path, verilog=artifact.verilog)
    assert json.loads(json_path.read_bytes())["proof_transforms"] is None
    assert "Proof transforms: unknown" in text_path.read_text(encoding="utf-8")

    path.write_bytes(ordinary.verilog.encode("utf-8"))
    with pytest.raises(ValueError, match="does not match the SystemVerilog file"):
        write_guarantee_summary(graph, path, verilog=artifact)


def test_summary_checks_graph_identity_and_transform_chain() -> None:
    """Reject a nonmatching graph, a changed final output and a broken history."""
    graph = parse_ir(_LIF_GRAPH)
    ordinary = RtlArtifact.emit(graph)
    first = ordinary.with_proof_transform(
        "whitebox_taps", taps=[StateTap("first_probe", "v4_v_out", "15", True)]
    )
    second = first.with_proof_transform(
        "whitebox_taps", taps=[StateTap("second_probe", "v4_v_out", "15", True)]
    )
    result = summarize_ir_text(graph.name, graph.to_text(), second)
    applications = result["proof_transforms"]
    assert len(applications) == 2
    assert applications[0]["output_sv_sha256"] == applications[1]["input_sv_sha256"]
    assert applications[1]["output_sv_sha256"] == result["sv_sha256"]

    with pytest.raises(ValueError, match="different graph"):
        summarize_ir_text(graph.name, graph.to_text() + "\n", second)
    with pytest.raises(ValueError, match="hashes do not match"):
        summarize_ir_text(graph.name, graph.to_text(), replace(second, verilog=ordinary.verilog))
    first_application, second_application = second.proof_transforms
    changed_application = replace(second_application, input_sv_sha256=result["sv_sha256"])
    broken_chain = replace(second, proof_transforms=(first_application, changed_application))
    with pytest.raises(ValueError, match="hashes do not match"):
        summarize_ir_text(graph.name, graph.to_text(), broken_chain)


@pytest.mark.parametrize("has_history", (False, True), ids=("empty-history", "other-origin"))
def test_summary_rejects_a_history_from_different_ordinary_rtl(
    tmp_path: Path, has_history: bool
) -> None:
    """Only the ordinary output of the named graph may start the proof history."""
    graph = parse_ir(_LIF_GRAPH)
    tapped = RtlArtifact.emit(graph).with_proof_transform(
        "whitebox_taps", taps=[StateTap("probe", "v4_v_out", "15", True)]
    )
    (first,) = tapped.proof_transforms
    history = (replace(first, input_sv_sha256="0" * 64),) if has_history else ()
    invalid = replace(tapped, proof_transforms=history)
    path = tmp_path / "lif.sv"
    path.write_bytes(tapped.verilog.encode("utf-8"))

    with pytest.raises(ValueError, match="ordinary compiler output"):
        write_guarantee_summary(graph, path, verilog=invalid)
    with pytest.raises(ValueError, match="ordinary compiler output"):
        summarize_ir_text(graph.name, graph.to_text(), invalid)
    assert not (tmp_path / "lif.guarantees.json").exists()


@pytest.mark.parametrize(
    ("kind", "input_digest", "output_digest", "message"),
    (
        ("unregistered", "0" * 64, "1" * 64, "unknown proof transform"),
        ("whitebox_taps", "f" * 63, "1" * 64, "lowercase hexadecimal SHA-256"),
        ("whitebox_taps", "0" * 64, "A" * 64, "lowercase hexadecimal SHA-256"),
    ),
)
def test_proof_application_validates_kind_and_digests(
    kind: str, input_digest: str, output_digest: str, message: str
) -> None:
    """Reject unregistered transforms and invalid recorded digests."""
    with pytest.raises(ValueError, match=message):
        ProofTransformApplication(cast(ProofTransformKind, kind), input_digest, output_digest)


@pytest.mark.parametrize(
    ("kind", "taps", "signals"),
    (
        ("whitebox_taps", (StateTap("replacement", "v2", "15", True),), ()),
        ("operator_abstraction", (), (LiftedSignal("v2", "proof", "15", True),)),
    ),
    ids=("different-parameters", "different-transform"),
)
def test_summary_replays_each_recorded_application(
    tmp_path: Path,
    kind: ProofTransformKind,
    taps: tuple[StateTap, ...],
    signals: tuple[LiftedSignal, ...],
) -> None:
    """Refuse a history with real hashes that describes a different RTL rewrite."""
    graph = parse_ir(_MULTIPLY_GRAPH)
    artifact = RtlArtifact.emit(graph).with_proof_transform(
        "whitebox_taps", taps=[StateTap("proof", "v2", "15", True)]
    )
    (application,) = artifact.proof_transforms
    invalid_application = replace(application, kind=kind, taps=taps, signals=signals)
    invalid = replace(artifact, proof_transforms=(invalid_application,))
    path = tmp_path / "multiply.sv"
    path.write_bytes(artifact.verilog.encode("utf-8"))

    with pytest.raises(ValueError, match="does not reproduce its recorded output"):
        write_guarantee_summary(graph, path, verilog=invalid)
    with pytest.raises(ValueError, match="does not reproduce its recorded output"):
        summarize_ir_text(graph.name, graph.to_text(), invalid)
    assert not (tmp_path / "multiply.guarantees.json").exists()


def test_proof_history_requires_the_selected_transform_parameters() -> None:
    """Validate the recorded parameter shape independently of the output hashes."""
    graph = parse_ir(_MULTIPLY_GRAPH)
    artifact = RtlArtifact.emit(graph).with_proof_transform(
        "whitebox_taps", taps=[StateTap("proof", "v2", "15", True)]
    )
    (application,) = artifact.proof_transforms
    with pytest.raises(ValueError, match="requires only state taps"):
        replace(application, taps=())
    with pytest.raises(ValueError, match="requires only lifted signals"):
        replace(application, kind="operator_abstraction")


def test_package_facade_exposes_registry_symbols() -> None:
    """The compiler package root exposes the proof-transform dispatch facade."""
    assert compiler.PROOF_TRANSFORMS is PROOF_TRANSFORMS
    assert compiler.apply_proof_transform is apply_proof_transform
    assert compiler.get_proof_transform is get_proof_transform
    assert compiler.list_proof_transforms is list_proof_transforms
    assert compiler.ProofTransformApplication is ProofTransformApplication
    assert compiler.RtlArtifact is RtlArtifact
    assert "apply_proof_transform" in compiler.__all__
    assert "list_proof_transforms" in compiler.__all__
    assert {"ProofTransformApplication", "RtlArtifact"} <= set(compiler.__all__)


def test_registry_classifies_only_opt_in_transforms() -> None:
    """Registered proof transforms are discoverable and disabled by default."""
    transforms = list_proof_transforms()
    assert transforms is PROOF_TRANSFORMS
    assert {transform.kind for transform in transforms} == {
        "whitebox_taps",
        "operator_abstraction",
    }
    assert all(not transform.default_enabled for transform in transforms)


def test_get_proof_transform_returns_metadata() -> None:
    """Lookup returns the selected transform and rejects unknown names."""
    whitebox = get_proof_transform("whitebox_taps")
    assert whitebox.module == "sc_neurocore.compiler.whitebox_taps"
    assert whitebox.entrypoint == "expose_state_taps"

    with pytest.raises(KeyError, match="unknown proof transform"):
        get_proof_transform("not_registered")


def test_apply_whitebox_transform_dispatches_to_real_implementation() -> None:
    """The registry dispatch path exposes real state taps, not a stub."""
    transformed = apply_proof_transform(
        "whitebox_taps",
        _MODULE,
        top="foo",
        taps=[StateTap("state_tap", "state", msb="W-1", signed=True)],
    )

    assert transformed == expose_state_taps(
        _MODULE,
        top="foo",
        taps=[StateTap("state_tap", "state", msb="W-1", signed=True)],
    )
    ports = parse_module_interface(transformed, "foo", params={"W": 8})
    assert any(port.name == "state_tap" and port.direction == "output" for port in ports)
    assert "assign state_tap = state;" in transformed


def test_apply_operator_abstraction_dispatches_to_real_implementation() -> None:
    """The registry dispatch path lifts multiplier products through the real transform."""
    transformed = apply_proof_transform(
        "operator_abstraction",
        _MODULE,
        top="foo",
        signals=[LiftedSignal("prod", "prod_free", msb="2*W-1", signed=True)],
    )

    assert transformed == abstract_to_free_inputs(
        _MODULE,
        top="foo",
        signals=[LiftedSignal("prod", "prod_free", msb="2*W-1", signed=True)],
    )
    ports = parse_module_interface(transformed, "foo", params={"W": 8})
    assert any(port.name == "prod_free" and port.direction == "input" for port in ports)
    assert "a * b" not in transformed
    assert "assign scaled = prod_free >>> 2;" in transformed


def test_apply_proof_transform_requires_payloads() -> None:
    """Dispatch fails closed when a transform-specific payload is missing."""
    with pytest.raises(ValueError, match="requires taps"):
        apply_proof_transform("whitebox_taps", _MODULE, top="foo")
    with pytest.raises(ValueError, match="requires signals"):
        apply_proof_transform("operator_abstraction", _MODULE, top="foo")


def test_apply_proof_transform_rejects_unknown_kind_at_runtime() -> None:
    """Runtime strings outside the typed transform set fail closed."""
    unknown = cast(ProofTransformKind, "not_registered")
    with pytest.raises(KeyError, match="unknown proof transform"):
        apply_proof_transform(unknown, _MODULE, top="foo")
