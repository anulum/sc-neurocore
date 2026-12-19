# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Clocked circular CORDIC Verilog

"""Emit a single-transaction serial circular CORDIC with a ready/valid interface."""

from __future__ import annotations

from textwrap import indent

from .cordic import (
    _GUARD_BITS,
    _ROTATION_FUNCTIONS,
    _check_function,
    _constants,
    cordic_latency,
)
from .cordic_rotation import _Mode, _rotation


def _vectoring(function: str, fraction: int, width: int) -> _Mode:
    """Emit vectoring with a bounded shared left shift and exact axial results."""
    horizontal = (
        "{{(ACC_WIDTH-DATA_WIDTH){argument1[DATA_WIDTH-1]}}, argument1}"
        if function == "atan2"
        else f"{width}'sd{1 << fraction}"
    )
    internal = fraction + _GUARD_BITS
    return _Mode(
        declarations=f"""
  localparam signed [ACC_WIDTH-1:0] NORMALISED = {width}'sd{1 << internal};
  localparam NORMALISE_STEPS = {internal};
  wire signed [ACC_WIDTH-1:0] input_x = {horizontal};
  wire signed [ACC_WIDTH-1:0] input_y = {{{{(ACC_WIDTH-DATA_WIDTH){{argument0[DATA_WIDTH-1]}}}}, argument0}};
  reg negative_x, negative_y, axial;
  reg signed [ACC_WIDTH-1:0] axis_angle;
  wire signed [ACC_WIDTH-1:0] quadrant_angle = negative_x ? PI - z : z;
  wire signed [ACC_WIDTH-1:0] internal_result =
      axial ? axis_angle : (negative_y ? -quadrant_angle : quadrant_angle);
""",
        accept="""
          x <= input_x < 0 ? -input_x : input_x;
          y <= input_y < 0 ? -input_y : input_y;
          z <= 0;
          negative_x <= input_x < 0;
          negative_y <= input_y < 0;
          axial <= input_x == 0 || input_y == 0;
          if (input_y == 0) axis_angle <= input_x < 0 ? PI : 0;
          else axis_angle <= input_y < 0 ? -HALF_PI : HALF_PI;
""",
        prepare="""
        PREPARE: begin
          if (!axial && x < NORMALISED && y < NORMALISED) begin
            x <= x <<< 1;
            y <= y <<< 1;
          end
          if (step == NORMALISE_STEPS - 1) begin
            step <= 0;
            state <= ITERATE;
          end else step <= step + 1'b1;
        end
""",
        iterate="""
          if (!axial && y > 0) begin
            x <= x + shift_y;
            y <= y - shift_x;
            z <= z + micro_angle;
          end else if (!axial && y < 0) begin
            x <= x - shift_y;
            y <= y + shift_x;
            z <= z - micro_angle;
          end
""",
    )


def _output_rounding(width: int, mode: _Mode) -> str:
    """Round a signed coordinate, folding the Q8.8 quadrant sign into the carry."""
    if not mode.registered_shifts:
        return f"""  wire signed [ACC_WIDTH-1:0] rounded =
      (internal_result + {width}'sd{1 << (_GUARD_BITS - 1)}) >>> {_GUARD_BITS};"""
    # For s = 1024*q + r with 0 <= r < 1024, the negated result is
    # -q - (r > 512). Keeping the high 12 bits preserves accumulator wrap.
    return """  wire [11:0] whole = internal_result[21:10];
  wire [9:0] tail_bits = internal_result[9:0];
  wire increment = opposite_quadrant ? tail_bits <= 10'd512 : tail_bits[9];
  wire signed [11:0] rounded_word =
      (opposite_quadrant ? ~whole : whole) + {11'd0, increment};
  wire signed [ACC_WIDTH-1:0] rounded = {{10{rounded_word[11]}}, rounded_word};"""


def _iteration(mode: _Mode) -> str:
    """Advance the angle index exactly once per completed micro-rotation."""
    update = f"""{mode.iterate}
          if (step == ITERATIONS - 1) state <= OUTPUT_RESULT;
          else step <= step + 1'b1;
"""
    if not mode.registered_shifts:
        return update
    return f"""          if (!saved) begin
            sx <= shift_x;
            sy <= shift_y;
            saved <= 1;
          end else begin
            saved <= 0;
{indent(update, "  ")}          end
"""


def emit_cordic_verilog(function: str, *, data_width: int = 16, fraction: int = 8) -> str:
    """Emit a clocked ``cordic_unit`` for one circular function.

    Parameters
    ----------
    function : str
        One of sin, cos, arctan or atan2. For atan2, argument0 is the vertical
        coordinate and argument1 is the horizontal coordinate.
    data_width, fraction : int, optional
        Signed input and output geometry, as for standalone function units.

    Returns
    -------
    str
        Synthesisable Verilog. A rising edge with in_valid and in_ready
        accepts one transaction. The synchronous active-high rst aborts
        any current transaction. The result stays stable while out_valid
        is asserted until a rising edge with out_ready consumes it.
        See :func:`cordic_latency` for the exact latency in edges.

    Raises
    ------
    TypeError
        If the operation or geometry has the wrong type.
    ValueError
        If the operation or geometry is unsupported.

    """
    _check_function(function, data_width, fraction)
    constants = _constants(fraction)
    internal = fraction + _GUARD_BITS
    width = max(data_width + 3, internal + 4)
    mode = (
        _rotation(function, data_width, fraction, constants.wide_pi, constants.inverse_gain, width)
        if function in _ROTATION_FUNCTIONS
        else _vectoring(function, fraction, width)
    )
    reset_shift = "      saved <= 0;\n" if mode.registered_shifts else ""
    second_port = (
        f"  input wire signed [{data_width - 1}:0] argument1,\n" if function == "atan2" else ""
    )
    angle_cases = "\n".join(
        f"      7'd{index}: micro_angle = {width}'sd{angle};"
        for index, angle in enumerate(constants.angles)
    )
    shift_msb = (len(constants.angles) - 1).bit_length() - 1
    limit = 1 << (data_width - 1)
    latency = cordic_latency(function, data_width=data_width, fraction=fraction)
    return f"""// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Serial circular CORDIC
// Function {function}, signed {data_width}-bit words, {fraction} fractional bits.
// Latency from accepted request to valid result is {latency} clock edges.
module cordic_unit(
  input wire clk,
  input wire rst,
  input wire in_valid,
  output wire in_ready,
  input wire signed [{data_width - 1}:0] argument0,
{second_port}  output wire out_valid,
  input wire out_ready,
  output reg signed [{data_width - 1}:0] result
);
  localparam DATA_WIDTH = {data_width};
  localparam ACC_WIDTH = {width};
  localparam ITERATIONS = {len(constants.angles)};
  localparam signed [ACC_WIDTH-1:0] PI = {width}'sd{constants.pi};
  localparam signed [ACC_WIDTH-1:0] HALF_PI = {width}'sd{constants.half_pi};
  localparam signed [ACC_WIDTH-1:0] OUTPUT_MIN = -{width}'sd{limit};
  localparam signed [ACC_WIDTH-1:0] OUTPUT_MAX = {width}'sd{limit - 1};

  localparam [2:0] IDLE = 0, PREPARE = 1, QUADRANT = 2,
                   ITERATE = 3, OUTPUT_RESULT = 4, HOLD = 5,
                   PHASE_MAGNITUDE = 6, PHASE_ROUND = 7;
  reg [2:0] state;
  reg [6:0] step;
  reg signed [ACC_WIDTH-1:0] x, y, z;
  reg signed [ACC_WIDTH-1:0] micro_angle;
  // Only ITERATE consumes these shifts. Other states count beyond ITERATIONS.
  wire [{shift_msb}:0] shift_amount = step[{shift_msb}:0];
  wire signed [ACC_WIDTH-1:0] shift_x = x >>> shift_amount;
  wire signed [ACC_WIDTH-1:0] shift_y = y >>> shift_amount;
{mode.declarations}
{_output_rounding(width, mode)}

  assign in_ready = !rst && state == IDLE;
  assign out_valid = !rst && state == HOLD;

  always @* begin
    case (step)
{angle_cases}
      default: micro_angle = 0;
    endcase
  end

  always @(posedge clk) begin
    if (rst) begin
      state <= IDLE;
      step <= 0;
{reset_shift}      result <= 0;
    end else begin
      case (state)
        IDLE: if (in_valid) begin
          step <= 0;
          state <= PREPARE;
{mode.accept}
        end
{mode.prepare}
        ITERATE: begin
{_iteration(mode)}        end
        OUTPUT_RESULT: begin
          if (rounded < OUTPUT_MIN) result <= OUTPUT_MIN[DATA_WIDTH-1:0];
          else if (rounded > OUTPUT_MAX) result <= OUTPUT_MAX[DATA_WIDTH-1:0];
          else result <= rounded[DATA_WIDTH-1:0];
          state <= HOLD;
        end
        HOLD: if (out_ready) state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end
endmodule
"""
