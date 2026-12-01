# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Typed word and register evidence packets

"""Exercise every typed opcode and simultaneous register transactions on native RTL."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import pytest

from sc_neurocore.cli import main
from sc_neurocore.compiler.equivalence_check import formal_tools_available
from sc_neurocore.compiler.ir_equivalence import check_graph_equivalence, prepare_graph_reference
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from tests.engine_requirement import require_engine
from tests.test_evidence_packet import TOOL_TIMEOUT_S, require_simulator

require_engine()

_WORDS = (
    ("add", "%0, %1", "i5"),
    ("sub", "%0, %1", "i5"),
    ("mul", "%0, %1", "i5"),
    ("div", "%0, %1", "i5"),
    ("rem", "%0, %1", "i5"),
    ("div", "%3, %4", "u5"),
    ("rem", "%3, %4", "u5"),
    ("and", "%0, %1", "i5"),
    ("or", "%0, %1", "i5"),
    ("xor", "%0, %1", "i5"),
    ("not", "%0", "i5"),
    ("neg", "%0", "i5"),
    ("shl", "%0, %1", "i5"),
    ("lshr", "%0, %1", "i5"),
    ("ashr", "%0, %1", "i5"),
    *((f"cmp_{op}", "%0, %1", "bool") for op in ("eq", "ne", "lt", "le", "gt", "ge")),
    ("cmp_lt", "%3, %4", "bool"),
    ("resize", "%0", "i8"),
    ("resize", "%3", "u8"),
    ("resize", "%2", "u5"),
    ("bitcast", "%0", "fixed<5,2>"),
    ("select", "%2, %0, %1", "i5"),
    ("clamp", "%0, -6, 5", "i5"),
    ("round", "%0, 0, half_even", "i5"),
    *(
        ("round", f"%0, 2, {mode}", "i5")
        for mode in ("floor", "toward_zero", "half_up", "half_away", "half_even")
    ),
)

_REGISTERS = """sc.graph @word_registers {
  %0 = sc.input "advance" : bool
  %1 = sc.input "delta_word" : i5
  %2 = sc.constant -7 : i5
  %3 = sc.constant 9 : i5
  %4 = sc.state %2 : i5
  %5 = sc.state %3 : i5
  %6 = sc.word add %4, %1 : i5
  %7 = sc.store %4, %5, enable=%0
  %8 = sc.store %5, %6, enable=%0
  %9 = sc.word delay %4 : i5
  %10 = sc.constant 0 : u1
  %11 = sc.state %10 : u1
  %12 = sc.word bitcast %0 : u1
  %13 = sc.store %11, %12, enable=none
  sc.output "first" %4
  sc.output "second" %5
  sc.output "previous_first" %9
  sc.output "accepted" %11
}
"""


def _word_graph() -> str:
    """Declare the complete result interface of the typed scalar fixture."""
    lines = [
        "sc.graph @typed_words {",
        '  %0 = sc.input "lhs" : i5',
        '  %1 = sc.input "rhs" : i5',
        '  %2 = sc.input "take_left" : bool',
        "  %3 = sc.word bitcast %0 : u5",
        "  %4 = sc.word bitcast %1 : u5",
    ]
    lines.extend(
        f"  %{index} = sc.word {opcode} {operands} : {type_}"
        for index, (opcode, operands, type_) in enumerate(_WORDS, 5)
    )
    lines.extend(f'  sc.output "out_{index}" %{index}' for index in range(5, 5 + len(_WORDS)))
    return "\n".join((*lines, "}", ""))


def _expected_words(inputs: list[int]) -> list[int]:
    """Calculate each observation with exact rational rounding and raw word masks."""
    left, right, choice = inputs
    lhs, rhs = (word if word < 16 else word - 32 for word in (left, right))
    ratio = Fraction(lhs, rhs) if rhs else Fraction(0)
    rounded = Fraction(lhs, 4)
    half = Fraction(1, 2)
    raw = (
        lhs + rhs,
        lhs - rhs,
        lhs * rhs,
        int(ratio),
        lhs - int(ratio) * rhs if rhs else 0,
        left // right if right else 0,
        left % right if right else 0,
        left & right,
        left | right,
        left ^ right,
        ~left,
        -lhs,
        left << right,
        left >> right,
        lhs >> right,
        lhs == rhs,
        lhs != rhs,
        lhs < rhs,
        lhs <= rhs,
        lhs > rhs,
        lhs >= rhs,
        left < right,
        lhs,
        left,
        choice,
        left,
        left if choice else right,
        max(-6, min(5, lhs)),
        lhs,
        rounded // 1,
        int(rounded),
        (rounded + half) // 1,
        int(rounded + (half if lhs >= 0 else -half)),
        round(rounded),
    )
    return [
        int(value) & (255 if kind.endswith("8") else 31)
        for value, (_, _, kind) in zip(raw, _WORDS, strict=True)
    ]


def _expected_registers(stimulus: list[dict[str, int | list[int]]]) -> list[list[int]]:
    """Evaluate next values simultaneously from the preceding committed snapshot."""
    first, second, delayed, accepted = 25, 9, 0, 0
    observed = []
    for row in stimulus:
        inputs = row["inputs"]
        assert isinstance(inputs, list)
        enable, delta = inputs
        if not row["rst_n"]:
            first, second, delayed, accepted = 25, 9, 0, 0
        else:
            delayed, accepted = first, enable
            if enable:
                first, second = second, (first + delta) % 32
        observed.append([first, second, delayed, accepted])
    return observed


@pytest.mark.parametrize("registers", [False, True], ids=["ops", "registers"])
def test_typed_register_packet_round_trips(registers: bool, tmp_path: Path) -> None:
    """Run exact compiled words and feedback through the export and verifier CLI."""
    require_simulator()
    source = tmp_path / "design.sc"
    source.write_text(_REGISTERS if registers else _word_graph(), encoding="utf-8")
    packet = tmp_path / "packet"
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(source),
                "-o",
                str(packet),
                "--target",
                "ecp5",
                "--cycles",
                "48",
                "--equivalence-depth",
                "8",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    stimuli = json.loads((packet / "cosim/stimulus.json").read_bytes())
    expected = (
        _expected_registers(stimuli)
        if registers
        else [_expected_words(row["inputs"]) for row in stimuli]
    )
    for name in ("reference_trace.json", "rtl_trace.json"):
        assert json.loads((packet / "cosim" / name).read_bytes()) == expected
    verdict = json.loads((packet / "formal/graph_equivalence.json").read_bytes())
    assert verdict["engine"] == "smtbmc yices"
    assert verdict["verdict"] == ("PASS" if formal_tools_available("yices") else "UNAVAILABLE")
    metadata = json.loads((packet / "parameters.json").read_bytes())
    if registers:
        assert verdict["minimum_depth"] == 6
        stores = [node for node in metadata["operations"] if node["kind"] == "state"]
        assert [len(node["operands"]) for node in stores] == [3, 3, 2]
        assert stores[0]["parameters"] == {"result_type": "i5"}
    else:
        for node in metadata["operations"]:
            if node["parameters"]["opcode"] == "round":
                assert node["parameters"]["rounding"] in {
                    "floor",
                    "toward_zero",
                    "half_up",
                    "half_away",
                    "half_even",
                }


def test_wide_word_quotient_preserves_input_before_wrapping(tmp_path: Path) -> None:
    """Compare signed 65-bit quotients, including the minimum divided by minus one."""
    require_simulator()
    source = tmp_path / "wide.sc"
    source.write_text(
        """sc.graph @wide_words {
  %0 = sc.input "dividend" : i65
  %1 = sc.constant -1 : i5
  %2 = sc.word resize %1 : i65
  %3 = sc.word div %0, %2 : i65
  %4 = sc.word rem %0, %2 : i65
  sc.output "quotient" %3
  sc.output "residue" %4
}
""",
        encoding="utf-8",
    )
    packet = tmp_path / "packet"
    assert (
        main(
            [
                "evidence-packet",
                "export",
                str(source),
                "-o",
                str(packet),
                "--target",
                "ecp5",
                "--cycles",
                "16",
                "--pnr-timeout-seconds",
                str(TOOL_TIMEOUT_S),
            ]
        )
        == 0
    )
    assert main(["evidence-packet", "verify", str(packet)]) == 0
    stimuli = json.loads((packet / "cosim/stimulus.json").read_bytes())
    words = [row["inputs"][0] for row in stimuli]
    assert 1 << 64 in words
    expected = [[-word % (1 << 65), 0] for word in words]
    for name in ("reference_trace.json", "rtl_trace.json"):
        assert json.loads((packet / "cosim" / name).read_bytes()) == expected
    verdict = json.loads((packet / "formal/graph_equivalence.json").read_bytes())
    assert verdict["verdict"] == ("PASS" if formal_tools_available("yices") else "UNAVAILABLE")


@pytest.mark.parametrize(
    ("old", "new", "diagnostic"),
    [
        ("add %0, %1", "add %0", "invalid typed word instruction"),
        ("0, half_even", "0, half_unknown", "invalid typed word rounding"),
        ("0, half_even", "5, half_even", "shift below the word width"),
        ("-6, 5 : i5", "6, -5 : i5", "bounds must be ordered"),
    ],
)
def test_corrupted_word_instruction_is_not_admitted(old: str, new: str, diagnostic: str) -> None:
    """Refuse unsupported changes to typed instructions in a persisted IR record."""
    from sc_neurocore_engine import parse_ir

    design = RtlArtifact.emit(parse_ir(_word_graph()))
    assert design.ir_text.count(old) == 1
    with pytest.raises(ValueError, match=diagnostic):
        prepare_graph_reference(design.name, design.ir_text.replace(old, new), design.verilog)


def test_missing_register_update_is_refuted() -> None:
    """Find a counterexample when the DUT loses an enabled feedback update."""
    from sc_neurocore_engine import parse_ir

    design = RtlArtifact.emit(parse_ir(_REGISTERS))
    line = "else if (advance) v4 <= v5;"
    assert design.verilog.count(line) == 1
    broken = design.verilog.replace(line, "else if (advance) v4 <= v4;")
    result = check_graph_equivalence(design.name, design.ir_text, broken, depth=8)
    assert result.verdict == ("FAIL" if formal_tools_available("yices") else "UNAVAILABLE")


@pytest.mark.parametrize(
    ("old", "new", "diagnostic"),
    [
        ("enable=none", "enable=%12", "Boolean enable"),
        ("sc.store %5,", "sc.store %4,", "unique register driver"),
        ("  %8 = sc.store %5, %6, enable=%0\n", "", "exactly one sc.store"),
        ("sc.state %2 : i5", "sc.state %1 : i5", "scalar constant initializer"),
    ],
)
def test_corrupted_register_contract_is_not_admitted(old: str, new: str, diagnostic: str) -> None:
    """Refuse broken bindings even when the matching original RTL still exists."""
    from sc_neurocore_engine import parse_ir

    design = RtlArtifact.emit(parse_ir(_REGISTERS))
    assert design.ir_text.count(old) == 1
    with pytest.raises(ValueError, match=diagnostic):
        prepare_graph_reference(design.name, design.ir_text.replace(old, new), design.verilog)
