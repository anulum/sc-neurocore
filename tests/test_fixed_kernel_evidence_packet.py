# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evidence for fixed Kuramoto and attention graphs

"""Check packed output words through the native compiler and public evidence CLI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.equivalence_check import formal_tools_available
from sc_neurocore.compiler.ir_equivalence import check_graph_equivalence, prepare_graph_reference
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from tests.test_evidence_packet import TOOL_TIMEOUT_S, require_simulator

_KURAMOTO = """sc.graph @coupled_phases {
  %0 = sc.constant [-0.0625, 0.0625, 3.141592653589793] : vec<fixed<24,16>,3>
  %1 = sc.constant [1.0, -0.5, 0.25] : vec<fixed<24,16>,3>
  %2 = sc.constant [0.0, 1.5, 0.0, 0.5, 0.0, -0.75, -1.0, 0.25, 0.0] : vec<fixed<24,16>,9>
  %3 = sc.kuramoto_step %0, omega=%1, K=%2, dt=0.125 : rate
  sc.output "result" %3
}
"""
_ATTENTION = """sc.graph @rectangular_attention {
  %0 = sc.constant [1.0, 0.5, -0.75, 0.25] : vec<fixed<24,16>,4>
  %1 = sc.constant [0.0, 1.0, -1.0, 0.25, 4.0, -4.0] : vec<fixed<24,16>,6>
  %2 = sc.constant [0.5, -1.0, 0.0, 2.0, -2.5, 3.0] : vec<fixed<24,16>,6>
  %3 = sc.softmax_attention %0, %1, %2, dim_k=2 : rate
  sc.output "result" %3
}
"""
_WRAPPED_SCORES = """sc.graph @wrapped_attention_scores {
  %0 = sc.constant [1.0] : vec<fixed<24,16>,1>
  %1 = sc.constant [-128.0, 127.0, 0.0] : vec<fixed<24,16>,3>
  %2 = sc.constant [0.5, -1.0, 2.0] : vec<fixed<24,16>,3>
  %3 = sc.softmax_attention %0, %1, %2, dim_k=1 : rate
  sc.output "result" %3
}
"""


@pytest.mark.parametrize(
    ("source", "lanes"),
    [
        (_KURAMOTO, (5300, 410373, 207132)),
        (_ATTENTION, (-106089, 132253, 9120, 59421)),
        (_WRAPPED_SCORES, (6330,)),
    ],
    ids=["phase-wrap", "rectangular-attention", "signed-score-wrap"],
)
def test_export_fixed_kernel_evidence(source: str, lanes: tuple[int, ...], tmp_path: Path) -> None:
    """Export, verify, simulate and prove the concrete instance's packed result.

    Parameters
    ----------
    source : str
        Authored native IR for the constant kernel.
    lanes : tuple of int
        Independent bit-true fixture words in native output order.
    tmp_path : Path
        Private directory for the graph and its evidence.
    """
    require_simulator()
    design = tmp_path / "design.sc"
    design.write_text(source, encoding="utf-8")
    packet = tmp_path / "packet"
    args = [
        "evidence-packet",
        "export",
        str(design),
        "-o",
        str(packet),
        "--cycles",
        "8",
        "--pnr-timeout-seconds",
        str(TOOL_TIMEOUT_S),
    ]
    assert main(args) == 0
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    word = sum((lane & 0xFFFFFF) << (index * 24) for index, lane in enumerate(lanes))
    for name in ("rtl_trace.json", "reference_trace.json"):
        assert json.loads((packet / "cosim" / name).read_bytes()) == [[word]] * 8
    proof = json.loads((packet / "formal" / "graph_equivalence.json").read_bytes())
    assert proof["engine"] == "smtbmc yices"
    assert proof["verdict"] == ("PASS" if formal_tools_available("yices") else "UNAVAILABLE")
    jobs = json.loads((packet / "formal" / "formal.json").read_bytes())
    assert jobs["jobs"] == []


@pytest.mark.parametrize("source", [_KURAMOTO, _ATTENTION], ids=["kuramoto", "attention"])
def test_fixed_kernel_proof_detects_changed_rtl(source: str) -> None:
    """The concrete miter refutes a one-bit change to either emitted output.

    Parameters
    ----------
    source : str
        Constant kernel graph to compile before changing its output assignment.
    """
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(source))
    assignment = "assign result = v3;"
    assert artifact.verilog.count(assignment) == 1
    changed = artifact.verilog.replace(assignment, "assign result = v3 ^ 1'b1;", 1)
    proof = check_graph_equivalence(artifact.name, artifact.ir_text, changed, depth=4)
    assert proof.verdict == ("FAIL" if formal_tools_available("yices") else "UNAVAILABLE")


@pytest.mark.parametrize(
    ("source", "original", "replacement", "message"),
    [
        (_KURAMOTO, "omega=%1", "omega=%2", "matching constant vectors"),
        (_KURAMOTO, "K=%2", "K=%0", "square coupling"),
        (_ATTENTION, "dim_k=2", "dim_k=0", "complete nonempty constant matrix rows"),
        (_ATTENTION, "dim_k=2", "dim_k=3", "complete nonempty constant matrix rows"),
        (_ATTENTION, "dim_k=2", "dim_k=4", "complete nonempty constant matrix rows"),
        (
            _ATTENTION,
            "%1, %2, dim_k=2",
            "%1, %0, dim_k=2",
            "complete nonempty constant matrix rows",
        ),
    ],
)
def test_fixed_kernel_reference_refuses_changed_shape(
    source: str, original: str, replacement: str, message: str
) -> None:
    """A changed IR shape cannot use the original emitted kernel's evidence.

    Parameters
    ----------
    source : str
        Graph used to emit the original hardware.
    original : str
        Canonical IR fragment carrying an operand or a dimension.
    replacement : str
        Fragment describing an inconsistent geometry.
    message : str
        Diagnostic identifying the rejected kernel contract.
    """
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(source))
    assert artifact.ir_text.count(original) == 1
    changed = artifact.ir_text.replace(original, replacement, 1)
    with pytest.raises(ValueError, match=message):
        prepare_graph_reference(artifact.name, changed, artifact.verilog)


def test_attention_refuses_wrapped_zero_normalizer() -> None:
    """Refuse numeric evidence when the real kernel's 32-bit exp sum wraps to zero."""
    from sc_neurocore_engine.ir import ScGraphBuilder

    count = 1 << 16
    builder = ScGraphBuilder("normalization_wrap")
    query = builder.constant_f64_vec([0.0], "vec<fixed<24,16>,1>")
    keys = builder.constant_f64_vec([0.0] * count, f"vec<fixed<24,16>,{count}>")
    values = builder.constant_f64_vec([1.0] * count, f"vec<fixed<24,16>,{count}>")
    builder.output("result", builder.softmax_attention(query, keys, values, 1))
    artifact = RtlArtifact.emit(builder.build())
    with pytest.raises(ValueError, match="zero fixed-point normalisation sum"):
        prepare_graph_reference(artifact.name, artifact.ir_text, artifact.verilog)
