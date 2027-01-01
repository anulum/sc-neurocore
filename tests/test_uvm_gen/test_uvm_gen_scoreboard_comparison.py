# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of what a generated UVM bench counts, compares and covers

"""Each setting of the scoreboard and of the coverage changes the text, or is refused."""

from __future__ import annotations

import re
from typing import Any

import pytest

from sc_neurocore.uvm_gen import CoverageSpec, RTLModule, ScoreboardConfig, UVMGenerator

MIXED = RTLModule.from_verilog_source(
    "module mixed(input wire clk, input wire rst, input wire [7:0] a, input wire signed [3:0] b,"
    " output reg fired, output reg [7:0] y, output reg signed [7:0] v,"
    " output reg [2:0] spike_bus); endmodule"
)


def _scoreboard(**settings: Any) -> str:
    """Return the scoreboard for these settings."""
    return UVMGenerator(scoreboard=ScoreboardConfig(**settings)).generate(MIXED).scoreboard_sv


def _write_body(text: str) -> list[str]:
    """Return the statements of the scoreboard for one transaction."""
    body = text[text.index("function void write(") :]
    return [line.strip() for line in body[: body.index("endfunction")].splitlines()[1:]]


def test_a_tolerance_allows_that_many_wrong_bits_and_no_unknown_one() -> None:
    """Without a tolerance each bit must agree; with one the wrong bits are counted."""
    golden = {"y": "txn.a", "v": "'0", "spike_bus": "'0"}
    exact = _scoreboard(check_golden_comparison=True, golden_expressions=golden)
    assert "if (txn.y !== expected_y) begin" in exact
    loose = _scoreboard(check_golden_comparison=True, golden_expressions=golden, tolerance_bits=2)
    assert (
        "if ($isunknown(txn.y ^ expected_y) || $countones(txn.y ^ expected_y) > 2) begin" in loose
    )
    assert "!==" not in loose


def test_the_probability_of_an_unsigned_word_is_reported_for_the_run() -> None:
    """A signed word is a number, so only the other words have a share of ones."""
    text = _scoreboard()
    assert "longint unsigned ones_y, bits_y;" in text
    assert "ones_y += $countones(txn.y);" in text
    assert "bits_y += 8;" in text
    assert "real'(ones_y) / real'(bits_y)" in text
    assert "ones_v" not in text
    assert "probability" not in _scoreboard(check_probability=False)


def test_a_scoreboard_counts_the_ones_of_every_spike_output() -> None:
    """One bit counts once, and a bus that is named as a spike counts each of its ones."""
    text = _scoreboard()
    assert "spike_count += $countones(txn.fired);" in text
    assert "spike_count += $countones(txn.spike_bus);" in text
    assert "spike_count += $countones(txn.y);" not in text


def test_nothing_is_declared_after_the_first_statement() -> None:
    """SystemVerilog refuses a declaration after a statement of the same block."""
    golden = {"y": "txn.a", "v": "'0", "spike_bus": "'0"}
    for line in _write_body(_scoreboard(check_golden_comparison=True, golden_expressions=golden)):
        assert not re.match(r"(int|logic|bit|real|longint)\b", line), line


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"tolerance_bits": -1}, "tolerance_bits"),
        ({"golden_model_type": "behavioural"}, "golden_model_type 'behavioural'"),
    ],
)
def test_a_comparison_that_is_not_generated_is_refused(
    settings: dict[str, Any], message: str
) -> None:
    """The refusal names the input, when it is made and when it is changed afterwards."""
    with pytest.raises(ValueError, match=message):
        ScoreboardConfig(**settings)
    changed = ScoreboardConfig()
    for name, value in settings.items():
        setattr(changed, name, value)
    with pytest.raises(ValueError, match=message):
        UVMGenerator(scoreboard=changed).generate(MIXED)


def test_a_map_of_properties_is_refused() -> None:
    """The generator makes the properties from the ports and reads no others."""
    with pytest.raises(ValueError, match="formal_property_map is not supported"):
        CoverageSpec(formal_property_map={"held": "y == 0"})


def test_every_input_word_is_crossed_with_every_output() -> None:
    """Each cross names two coverpoints that exist; without the setting there is none."""
    text = UVMGenerator().generate(MIXED).coverage_sv
    crosses = re.findall(r"(\w+): cross (\w+), (\w+);", text)
    assert [name for name, _, _ in crosses] == [
        f"{word}_{output}_cross"
        for word in ("a", "b")
        for output in ("fired", "y", "v", "spike_bus")
    ]
    points = set(re.findall(r"(\w+): coverpoint ", text))
    assert all({first, second} <= points for _, first, second in crosses)
    off = UVMGenerator(coverage=CoverageSpec(cross_coverage=False)).generate(MIXED).coverage_sv
    assert "cross" not in off


def test_the_ranges_of_a_signed_word_hold_its_negative_values() -> None:
    """The bins are counted without the sign, so they reach from one to one below all ones."""
    text = UVMGenerator().generate(MIXED).coverage_sv
    point = text[text.index("b_activity: coverpoint") :]
    assert point.startswith("b_activity: coverpoint $unsigned(txn.b) {")
    assert "bins mid[4] = {[1:14]};" in point
