# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Deep paired CORDIC pipeline

"""Emit phase decoding, split addition and final rounding for paired Q8.8 rotations."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

from .cordic import _constants, _GUARD_BITS


def _segment(reduced: int, low: int) -> int:
    """Encode the fold, first two directions and residual intercept in 21 bits."""
    tag = reduced >> 20
    phase = (reduced & 0x7FFFF) - (reduced & 0x80000)
    for angle in _constants(8).angles[:2]:
        tag = (tag << 1) | int(phase < 0)
        phase += angle if phase < 0 else -angle
    return (tag << 18) | ((phase - (low << _GUARD_BITS)) & 0x3FFFF)


@cache
def phase_rom(intercept: Callable[[int, int], int]) -> str:
    """Fold the first two rotations into 512 half-radian segments."""
    rows = []
    for high in range(512):
        start = (high if high < 256 else high - 512) << 7
        left = _segment(intercept(start, 0), 0)
        right = _segment(intercept(start + 127, 0), 127)
        # Direction changes and quadrant folds are separated by pi/4.
        # With a span below half a radian a row has at most one split.
        lo, hi = 0, 128
        if left != right:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if _segment(intercept(start + mid, 0), mid) == left:
                    lo = mid
                else:
                    hi = mid
        word = ((128 - hi) << 42) | (right << 21) | left
        rows.append(f"    table_data[{high}] = 49'h{word:013x};")
    return FRONT + "\n".join(rows) + DECODE


def split_rotation(i: int) -> tuple[str, str]:
    """Align direction, quadrant and residual with the two-step coordinate add."""
    j = i + 1
    decl = f"  reg delay_sign{i}, delay_f{i};\n"
    update = f"""    delay_sign{i} <= sy{i};
    delay_f{i} <= mid{i};
    sign{j} <= delay_sign{i};
    f{j} <= delay_f{i};"""
    if i >= 6:
        decl += f"  reg [19:0] delay_z{i};\n"
        update += f"\n    delay_z{i} <= az{i};\n    z{j} <= delay_z{i};"
    for axis in "xyz" if i < 6 else "xy":
        width = 8 if axis == "z" else 7
        a, b = f"a{axis}{i}", f"b{axis}{i}"
        r = f"z{j}" if axis == "z" else f"r{axis}{j}"
        decl += f"""  reg [{width}:0] {r}_lo;
  reg [{19 - width}:0] {r}_a, {r}_b;
"""
        update += f"""
    {r}_lo <= {{1'b0,{a}[{width - 1}:0]}} + {{1'b0,{b}[{width - 1}:0]}};
    {r}_a <= {a}[19:{width}];
    {r}_b <= {b}[19:{width}];
    {r} <= {{{r}_a + {r}_b + {r}_lo[{width}], {r}_lo[{width - 1}:0]}};"""
    return decl, update


FRONT = """  wire [L-1:0] incoming = {valid[L-2:0],in_valid};
  wire [L-1:0] feedback = ({L{!rst && advance}} & incoming) |
                          ({L{!rst && !advance}} & valid);
  always @(posedge clk) valid <= feedback;
  reg [48:0] table_data [0:511];
  initial begin
"""


DECODE = """
  end
  reg [48:0] row;
  reg [41:0] pair;
  reg [20:0] selected;
  reg choose;
  reg [41:0] choices;
  reg [6:0] low_delay;
  reg [6:0] low0,low1,low2,threshold;
  wire [7:0] cmp = {1'b0,low1} + {1'b0,threshold};
  reg signed [19:0] x2,y2;
  reg [17:0] phase;
  wire signed [19:0] z2 = {{2{phase[17]}},phase};
  reg f2;
  always @(posedge clk) if (advance) begin
    row <= table_data[argument0[15:7]];
    low0 <= argument0[6:0];
    low1 <= low0;
    threshold <= row[48:42];
    pair <= row[41:0];
    choose <= cmp[7];
    choices <= pair;
    low_delay <= low1;
    selected <= choose ? choices[41:21] : choices[20:0];
    low2 <= low_delay;
    phase <= selected[17:0] + {low2,10'd0};
    f2 <= selected[20];
    case (selected[19:18])
      2'd0: begin x2 <= 20'h136ea; y2 <= 20'h3a4be; end
      2'd1: begin x2 <= 20'h3a4be; y2 <= 20'h136ea; end
      2'd2: begin x2 <= 20'h3a4be; y2 <= 20'hec916; end
      2'd3: begin x2 <= 20'h136ea; y2 <= 20'hc5b42; end
    endcase
  end
"""


def round_outputs(split: bool) -> str:
    """Round both axes with the same sign and tie handling."""
    template = _SPLIT if split else _STANDARD
    return "".join(
        template.replace("@SUFFIX@", suffix).replace("@AXIS@", axis)
        for suffix, axis in (("", "y"), ("_cos", "x"))
    )


_STANDARD = """  reg signed [9:0] code@SUFFIX@;

  reg [9:0] whole@SUFFIX@;
  reg increment@SUFFIX@;
  wire [19:0] answer@SUFFIX@ = @AXIS@19;
  always @(posedge clk) if (advance) begin
    whole@SUFFIX@ <= answer@SUFFIX@[19:10] ^ {10{f19}};
    increment@SUFFIX@ <= f19 ? answer@SUFFIX@[9:0] <= 10'd512 : answer@SUFFIX@[9];
  end
  always @(posedge clk)
    if (rst) code@SUFFIX@ <= 0;
    else if (load) code@SUFFIX@ <= whole@SUFFIX@ + increment@SUFFIX@;
"""

_SPLIT = """  reg signed [9:0] code@SUFFIX@;

  reg [9:0] whole@SUFFIX@;
  reg increment@SUFFIX@;
  reg [9:0] upper@SUFFIX@;
  reg half@SUFFIX@, sticky@SUFFIX@, flip@SUFFIX@;
  wire [19:0] answer@SUFFIX@ = @AXIS@19;
  always @(posedge clk) if (advance) begin
    upper@SUFFIX@ <= answer@SUFFIX@[19:10];
    half@SUFFIX@ <= answer@SUFFIX@[9];
    sticky@SUFFIX@ <= |answer@SUFFIX@[8:0];
    flip@SUFFIX@ <= f19;
    whole@SUFFIX@ <= upper@SUFFIX@ ^ {10{flip@SUFFIX@}};
    increment@SUFFIX@ <= flip@SUFFIX@ ? (!half@SUFFIX@ || !sticky@SUFFIX@) : half@SUFFIX@;
  end
  always @(posedge clk)
    if (rst) code@SUFFIX@ <= 0;
    else if (load) code@SUFFIX@ <= whole@SUFFIX@ + increment@SUFFIX@;
"""
