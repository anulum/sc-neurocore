# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evidence for modular scalar arithmetic and packed reductions

"""Exercise arithmetic evidence through the public CLI, Icarus and bounded proof."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.equivalence_check import formal_tools_available
from sc_neurocore.compiler.ir_equivalence import check_graph_equivalence, prepare_graph_reference
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from tests.test_evidence_packet import TOOL_TIMEOUT_S, require_simulator

_SIGNED = """sc.graph @signed_arithmetic {
  %0 = sc.input "sample" : fixed<9,4>
  %1 = sc.input "vector" : vec<vec<i7,2>,2>
  %2 = sc.scale %0, factor=-0.602 : rate
  %3 = sc.offset %2, offset=0.125 : rate
  %4 = sc.reduce %1, mode=sum : rate
  %5 = sc.reduce %1, mode=max : rate
  %6 = sc.div_const %4, divisor=2 : u64
  sc.output "scaled" %2
  sc.output "shifted" %3
  sc.output "total" %4
  sc.output "largest" %5
  sc.output "quotient" %6
}
"""
_WIDE = """sc.graph @unsigned_arithmetic {
  %0 = sc.input "dividend" : u65
  %1 = sc.input "vector" : vec<u65,2>
  %2 = sc.input "small_word" : u5
  %3 = sc.div_const %0, divisor=2 : u64
  %4 = sc.reduce %1, mode=max : rate
  %5 = sc.reduce %1, mode=sum : rate
  %6 = sc.div_const %2, divisor=3 : u64
  %7 = sc.scale %2, factor=1.25 : rate
  %8 = sc.reduce %2, mode=sum : rate
  sc.output "quotient" %3
  sc.output "largest" %4
  sc.output "total" %5
  sc.output "third" %6
  sc.output "scaled" %7
  sc.output "scalar_sum" %8
}
"""
_MASK64 = (1 << 64) - 1


def _signed(word: int, width: int) -> int:
    """Interpret just the requested low bits as a signed binary integer."""
    modulus = 1 << width
    return word - modulus if word >= modulus // 2 else word


def _expect_signed(inputs: list[int]) -> list[int]:
    """Calculate the independently derived negative scale and signed lane result."""
    sample, packed = inputs
    lanes = [_signed((packed >> (7 * index)) & 127, 7) for index in range(4)]
    scaled = _signed(sample, 9) * -154 // 256
    total = sum(lanes) & _MASK64
    return [scaled & _MASK64, (scaled + 32) & _MASK64, total, max(lanes) & _MASK64, total // 2]


def _expect_wide(inputs: list[int]) -> list[int]:
    """Calculate before dropping high quotient and reduction result bits."""
    dividend, packed, small = inputs
    lanes = [packed % (1 << 65), packed >> 65]
    return [
        dividend // 2,
        max(lanes) & _MASK64,
        sum(lanes) & _MASK64,
        small // 3,
        small * 5 // 4,
        small,
    ]


@pytest.mark.parametrize(
    ("source", "expected", "target"),
    [(_SIGNED, _expect_signed, "ice40"), (_WIDE, _expect_wide, "ecp5")],
    ids=["signed", "wide"],
)
def test_verify_arithmetic_evidence(
    source: str, expected: Callable[[list[int]], list[int]], target: str, tmp_path: Path
) -> None:
    """Verify every emitted lane with an independent expectation from the saved stimulus.

    Parameters
    ----------
    source : str
        A complete signed or wide unsigned graph in canonical native IR.
    expected : callable
        Independent mapping from raw input words to expected output words.
    target : str
        Synthesis target for the graph's physical widths.
    tmp_path : Path
        Private graph and packet destination.
    """
    require_simulator()
    design, packet = tmp_path / "design.sc", tmp_path / "packet"
    design.write_text(source, encoding="utf-8")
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
                target,
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    stimulus = json.loads((packet / "cosim" / "stimulus.json").read_bytes())
    wanted = [expected(frame["inputs"]) for frame in stimulus]
    for name in ("reference_trace.json", "rtl_trace.json"):
        assert json.loads((packet / "cosim" / name).read_bytes()) == wanted
    metadata = json.loads((packet / "parameters.json").read_bytes())
    inputs = metadata["inputs"]
    operations = metadata["operations"]
    if source == _WIDE:
        assert any(frame["inputs"][0] >> 64 for frame in stimulus)
        assert (inputs[0]["width"], inputs[0]["signed"]) == (65, False)
        assert operations[0]["parameters"] == {"divisor": 2}
        assert operations[1]["parameters"] == {"mode": "max"}
    else:
        assert any(frame["inputs"][0] & 256 for frame in stimulus)
        assert (inputs[0]["fraction"], inputs[1]["count"], inputs[1]["signed"]) == (4, 4, True)
        assert operations[0]["parameters"] == {"factor_q88": -154}
        assert operations[1]["parameters"] == {"offset_q88": 32}
        assert operations[2]["format"]["signed"] is True
        assert operations[-1]["format"]["signed"] is False
    proof = json.loads((packet / "formal" / "graph_equivalence.json").read_bytes())
    assert proof["engine"] == "smtbmc yices"
    assert proof["verdict"] == ("PASS" if formal_tools_available("yices") else "UNAVAILABLE")


def test_arithmetic_proof_detects_fault_in_scale_output() -> None:
    """Reject a changed bit of the compiled scaled word under the same input graph."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_SIGNED))
    original = "assign scaled = v2;"
    assert artifact.verilog.count(original) == 1
    changed = artifact.verilog.replace(original, "assign scaled = v2 ^ 64'd1;", 1)
    outcome = check_graph_equivalence(artifact.name, artifact.ir_text, changed, depth=4)
    assert outcome.verdict == ("FAIL" if formal_tools_available("yices") else "UNAVAILABLE")


@pytest.mark.parametrize(
    ("old", "new", "diagnostic"),
    [
        ("divisor=2", "divisor=0", "positive u64"),
        ("mode=sum", "mode=median", "sum or max"),
        ("factor=-0.602", "factor=1e99", "finite signed Q8.8"),
    ],
)
def test_arithmetic_reference_refuses_corrupt_parameters(
    old: str, new: str, diagnostic: str
) -> None:
    """Refuse a damaged canonical record even when the original emitted RTL is intact."""
    from sc_neurocore_engine import parse_ir

    artifact = RtlArtifact.emit(parse_ir(_SIGNED))
    assert artifact.ir_text.count(old) == 1
    with pytest.raises(ValueError, match=diagnostic):
        prepare_graph_reference(artifact.name, artifact.ir_text.replace(old, new), artifact.verilog)
