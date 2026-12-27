# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The overflow proof follows every value of the generated datapath

"""The overflow proof covers each value that the generated datapath holds, not the result alone."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.compiler.equation_compiler import compile_to_verilog
from sc_neurocore.compiler.static_analysis import prove_no_overflow
from sc_neurocore.neurons.equation_builder import from_equations
from tests.neuron_rtl_support import needs_icarus, simulate

BENCH = """
module bench;
  reg clk = 0, rst_n;
  reg signed [15:0] current;
  wire spike;
  wire signed [15:0] state;
  integer code;
  dut circuit(.clk(clk), .rst_n(rst_n), .I_t(current), .spike_out(spike), .v_out(state));
  initial begin
    for (code = {low}; code <= {high}; code = code + {step}) begin
      rst_n = 0; current = code; #1 rst_n = 1;
      #1 clk = 1; #1 clk = 0;
      $display("%0d %0d", code, state);
    end
    $finish(0);
  end
endmodule
"""


@pytest.mark.parametrize(
    ("expression", "bounds", "term"),
    [
        ("a * b / c", {"a": (100, 100), "b": (100, 100), "c": (100, 100)}, "a * b"),
        ("(a * b - 1) * 0", {"a": (0, 20), "b": (0, 20)}, "a * b"),
        ("a / b * 0", {"a": (0, 100), "b": (0.5, 1)}, "a / b"),
        ("x * 0", {"x": (0, 200)}, "x"),
        ("300 - 299", {}, "300"),
        ("x / 0.001", {"x": (0, 0.01)}, "x / 0.001"),
        ("x / 0", {"x": (0, 1)}, "x / 0"),
        ("x / y", {"x": (0, 1), "y": (-1, 1)}, "x / y"),
        ("x / y", {"x": (0, 0.001), "y": (0.001, 0.001)}, "x / y"),
        ("x + y", {"x": (0, 100), "y": (0, 100)}, "x + y"),
        ("-x", {"x": (-128, 0)}, "-x"),
    ],
)
def test_the_first_value_that_can_leave_its_word_is_named(
    expression: str, bounds: dict[str, tuple[float, float]], term: str
) -> None:
    """A name, a constant, a product, a quotient or the result refuses the proof at Q8.8."""
    result = prove_no_overflow(expression, bounds)
    assert (result.proven_safe, result.limiting_term) == (False, term)


@pytest.mark.parametrize(
    ("expression", "bounds"),
    [
        ("(v - v_rest) / 10", {"v": (-128, 127), "v_rest": (-65, -65)}),
        ("(v - v_rest) / tau", {"v": (-128, 127), "v_rest": (-65, -65), "tau": (10, 20)}),
        ("-128 + x", {"x": (0, 100)}),
        ("-(-x)", {"x": (-128, 0)}),
        ("+x", {"x": (-128, 127.99609375)}),
    ],
)
def test_a_wide_sum_inside_the_expression_needs_no_word(
    expression: str, bounds: dict[str, tuple[float, float]]
) -> None:
    """Sums are carried at twice the word width until a product, a quotient or the result."""
    result = prove_no_overflow(expression, bounds)
    assert (result.proven_safe, result.limiting_term) == (True, "")


@pytest.mark.parametrize(
    ("expression", "bounds", "term"),
    [
        ("(x + x) * (x + x) * 0", {"x": (0.99, 0.99)}, "(x + x) * (x + x)"),
        ("(x + x + x) / y", {"x": (0.99, 0.99), "y": (0.9, 0.9)}, "(x + x + x) / y"),
    ],
)
def test_a_value_beyond_the_wide_wire_is_named(
    expression: str, bounds: dict[str, tuple[float, float]], term: str
) -> None:
    """At Q1.7 a product of two sums and a shifted numerator can leave even sixteen bits."""
    result = prove_no_overflow(expression, bounds, data_width=8, fraction=7)
    assert (result.proven_safe, result.limiting_term) == (False, term)


def test_the_rounding_of_a_reciprocal_counts() -> None:
    """One sixth is 43/256 at Q8.8, so six times 127.9 divided by six leaves the word."""
    result = prove_no_overflow("(x + x + x + x + x + x) / 6", {"x": (0, 127.9)})
    assert result.expr_interval.hi == pytest.approx(127.9)
    assert result.margin_hi > 0
    assert (result.proven_safe, result.limiting_term) == (False, "(x + x + x + x + x + x) / 6")


def test_a_number_between_the_last_code_and_the_next_is_not_claimed() -> None:
    """A bound above the largest representable number refuses the proof, though it rounds to it."""
    result = prove_no_overflow("x", {"x": (0, 127.9975)})
    assert result.margin_hi < 0
    assert (result.proven_safe, result.limiting_term) == (False, "x")


@pytest.mark.parametrize(
    ("expression", "term"), [("x - y", "x - y"), ("-x", "-x"), ("(x - y) + 5", "x - y")]
)
def test_an_unsigned_datapath_holds_no_negative_value(expression: str, term: str) -> None:
    """A difference or a turned sign that can fall below zero refuses an unsigned proof."""
    result = prove_no_overflow(expression, {"x": (1, 2), "y": (0, 3)}, signed=False)
    assert (result.proven_safe, result.limiting_term) == (False, term)


@pytest.mark.parametrize(
    "bounds", [(200.0, -200.0), (float("nan"), 1.0), (0.0, float("nan")), (0.0, float("inf"))]
)
def test_bounds_that_describe_no_interval_are_refused(bounds: tuple[float, float]) -> None:
    """Turned, undefined or endless bounds prove nothing."""
    with pytest.raises(ValueError, match="bounds of 'x' must be two finite numbers"):
        prove_no_overflow("x", {"x": bounds})


@needs_icarus
@pytest.mark.parametrize(("gain", "safe"), [(1.0, True), (100.0, False)])
def test_the_generated_circuit_agrees_with_the_proof(
    tmp_path: Path, gain: float, safe: bool
) -> None:
    """Where the proof holds, the circuit is right for every input; where it fails, it is not.

    ``gain * I / gain`` is ``I`` in real numbers. The state starts at zero and
    takes half of it in one step.
    """
    bounds = {"gain": (gain, gain), "I": (-100.0, 100.0)}
    assert prove_no_overflow("0.5 * (gain * I / gain)", bounds).proven_safe is safe
    neuron = from_equations(
        "dv/dt = gain * I / gain",
        threshold="v > 120",
        reset="v = 0",
        params={"gain": gain},
        init={"v": 0.0},
        dt=0.5,
    )
    circuit = compile_to_verilog(neuron, module_name="dut")
    lines = simulate(tmp_path, BENCH.format(low=-25600, high=25600, step=64), circuit)
    rows = [tuple(map(int, line.split())) for line in lines]
    assert len(rows) == 801
    assert all(abs(state - code / 2) <= 1 for code, state in rows) is safe
