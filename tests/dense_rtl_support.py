# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Drive the dense reference circuits with integer codes

"""Drive the dense circuits of ``hdl/`` and their envelope guard with integer codes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from tests.neuron_rtl_support import simulate

_HDL = Path(__file__).parents[1] / "hdl"
INPUT_WIDTH = 32
WEIGHT_WIDTH = 16


@dataclass(frozen=True)
class DenseCase:
    """Input codes, weight codes by output and input, and exponents of the blocks."""

    inputs: tuple[int, ...]
    weights: tuple[tuple[int, ...], ...]
    exponents: tuple[int, ...] = ()


@dataclass(frozen=True)
class DenseAnswer:
    """What a circuit reports by output, and the verdict of the guard on its bounds."""

    outputs: tuple[int, ...]
    bounds: tuple[int, ...]
    overflows: tuple[bool, ...]
    violations: tuple[bool, ...]


def _word(codes: Sequence[int], width: int) -> str:
    """Return a Verilog literal that holds the codes, the first one lowest."""
    word = sum((code % (1 << width)) << (index * width) for index, code in enumerate(codes))
    return f"{width * len(codes)}'h{word:x}"


def _lanes(word: str, width: int, count: int) -> list[int]:
    """Return the unsigned lanes of a printed hexadecimal word, the lowest first."""
    value = int(word, 16)
    return [value >> (index * width) & ((1 << width) - 1) for index in range(count)]


def _signed(code: int) -> int:
    """Return an output code with its sign."""
    return code - (1 << INPUT_WIDTH) if code >> (INPUT_WIDTH - 1) else code


def _bench(
    module: str, ports: tuple[str, str], cases: Sequence[DenseCase], bound: int, options: str
) -> str:
    """Return a bench that offers one case in each cycle and prints every answer."""
    outputs, inputs = len(cases[0].weights), len(cases[0].inputs)
    blocks = max(1, len(cases[0].exponents))
    extra = f", .{ports[1]}(exponents)" if ports[1] else ""
    steps = []
    for case in cases:
        weights = _word([code for row in case.weights for code in row], WEIGHT_WIDTH)
        steps.append(
            f"weights = {weights}; inputs = {_word(case.inputs, INPUT_WIDTH)}; "
            f"exponents = {_word(case.exponents or (0,), 3)}; valid = 1; @(negedge clk); show;"
        )
    return f"""
module bench;
  reg clk = 0, rst_n = 0, valid = 0;
  reg [{WEIGHT_WIDTH * inputs * outputs - 1}:0] weights = 0;
  reg [{INPUT_WIDTH * inputs - 1}:0] inputs = 0;
  reg [{3 * blocks - 1}:0] exponents = 0;
  wire ready, guarded, any, violated;
  wire [{INPUT_WIDTH * outputs - 1}:0] out;
  wire [{bound * outputs - 1}:0] bounds;
  wire [{outputs - 1}:0] overflows, violations;
  {module} #(.N_INPUTS({inputs}), .N_OUTPUTS({outputs}), .BOUND_WIDTH({bound}){options}) dut (
    .clk(clk), .rst_n(rst_n), .valid_in(valid), .{ports[0]}(weights){extra},
    .inputs_q1616(inputs), .valid_out(ready), .outputs_q1616(out),
    .abs_bounds_q1616(bounds), .overflow_vector(overflows), .overflow(any));
  sc_precision_envelope_guard #(.N_OUTPUTS({outputs}), .BOUND_WIDTH({bound})) guard (
    .clk(clk), .rst_n(rst_n), .valid_in(ready), .abs_bounds_q(bounds),
    .valid_out(guarded), .violation_vector(violations), .envelope_violation(violated));
  always #1 clk = ~clk;
  task show; $display("%b %h %h %b %b %b %b %b", ready, out, bounds, overflows, any,
    guarded, violations, violated); endtask
  initial begin
    @(negedge clk); show; rst_n = 1;
    {" ".join(steps)}
    valid = 0; @(negedge clk); show; @(negedge clk); show;
    $finish(0);
  end
endmodule
"""


def answers(
    directory: Path,
    module: str,
    ports: tuple[str, str],
    cases: Sequence[DenseCase],
    *,
    bound_width: int = 64,
    options: str = "",
) -> list[DenseAnswer]:
    """Return what a dense circuit and the guard behind it answer to each case.

    Parameters
    ----------
    directory : Path
        Folder for the files of the run.
    module : str
        Name of the circuit, which is also the name of its file in ``hdl``.
    ports : tuple of str
        Name of the weight port, and of the exponent port or an empty text.
    cases : sequence of DenseCase
        Cases of one shape, offered in consecutive cycles.
    bound_width : int
        Width of one reported bound.
    options : str
        Further parameter assignments, each with a leading comma.

    Returns
    -------
    list of DenseAnswer
        One answer for each case. An answer that comes late, lines that are not
        cleared by the reset or by an idle cycle, and an aggregate line that is not
        the disjunction of its lanes fail the test.
    """
    sources = [
        (_HDL / f"{name}.v").read_text(encoding="utf-8")
        for name in (module, "sc_precision_envelope_guard")
    ]
    lines = simulate(directory, _bench(module, ports, cases, bound_width, options), *sources)
    rows = [line.split() for line in lines]
    count = len(cases[0].weights)
    assert [row[0] for row in rows] == ["0", *"1" * len(cases), "0", "0"]
    assert [row[5] for row in rows] == ["0", "0", *"1" * len(cases), "0"]
    for row in (rows[0], rows[-2]):
        assert int("".join(row[1:3]), 16) == int(row[3] + row[4], 2) == 0
    for row in (rows[0], rows[-1]):
        assert int(row[6] + row[7], 2) == 0
    found = []
    for row, guard in zip(rows[1:-2], rows[2:-1]):
        assert (row[4], guard[7]) == (str(int("1" in row[3])), str(int("1" in guard[6])))
        found.append(
            DenseAnswer(
                tuple(_signed(code) for code in _lanes(row[1], INPUT_WIDTH, count)),
                tuple(_lanes(row[2], bound_width, count)),
                tuple(bit == "1" for bit in reversed(row[3])),
                tuple(bit == "1" for bit in reversed(guard[6])),
            )
        )
    return found
