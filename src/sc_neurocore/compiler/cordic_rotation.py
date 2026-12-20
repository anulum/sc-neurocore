# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — CORDIC rotation logic

"""Generate serial and split-cycle range reduction for sine and cosine."""

from __future__ import annotations

from dataclasses import dataclass

from .cordic import _GUARD_BITS, _RANGE_GUARD_BITS


@dataclass(frozen=True)
class _Mode:
    """Hold the declarations and state logic specific to one circular mode."""

    declarations: str
    accept: str
    prepare: str
    iterate: str
    registered_shifts: bool = False


def _serial_reduction(wide_width: int, wide_pi: int) -> str:
    """Declare the general one-bit-per-edge remainder datapath."""
    return f"""
  localparam WIDE_WIDTH = {wide_width};
  localparam REDUCTION_STEPS = DATA_WIDTH + {_RANGE_GUARD_BITS};
  localparam signed [WIDE_WIDTH-1:0] WIDE_PI = {wide_width}'sd{wide_pi};
  localparam [WIDE_WIDTH-1:0] PERIOD = {wide_width}'d{2 * wide_pi};
  reg [REDUCTION_STEPS-1:0] input_bits;
  reg [WIDE_WIDTH-2:0] remainder;
  reg negative_angle, opposite_quadrant, phase_negative;
  reg [WIDE_WIDTH-1:0] phase_magnitude;
  reg signed [ACC_WIDTH-1:0] phase;
  wire signed [DATA_WIDTH:0] extended_input = {{argument0[DATA_WIDTH-1], argument0}};
  wire [DATA_WIDTH:0] input_magnitude =
      extended_input < 0 ? -extended_input : extended_input;
  wire [WIDE_WIDTH-1:0] remainder_step = {{remainder, input_bits[REDUCTION_STEPS-1]}};
  wire [WIDE_WIDTH:0] subtraction =
      {{1'b0, remainder_step}} - {{1'b0, PERIOD}};
  wire [WIDE_WIDTH-1:0] reduced_step =
      subtraction[WIDE_WIDTH] ? remainder_step : subtraction[WIDE_WIDTH-1:0];
  wire [WIDE_WIDTH-1:0] unsigned_phase = {{1'b0, remainder}};
  wire upper_half = unsigned_phase >= WIDE_PI;
"""


def _compact_reduction(wide_pi: int) -> str:
    """Use the exhaustively checked 25-fractional-bit pi only for signed Q8.8."""
    # Drop 27 low bits from the F+44 constant, rounding to nearest.
    pi = (wide_pi + (1 << 26)) >> 27
    return f"""
  localparam WIDE_WIDTH = 29;
  localparam signed [WIDE_WIDTH-1:0] WIDE_PI = 29'sd{pi};
  localparam [WIDE_WIDTH-1:0] PERIOD = 29'd{2 * pi};
  reg saved;
  reg [10:0] angle_high;
  reg [9:0] angle_low;
  reg signed [ACC_WIDTH-1:0] sx, sy;
  reg [14:0] partial_diff;
  reg fold;
  reg [WIDE_WIDTH-2:0] remainder;
  reg negative_angle, opposite_quadrant, phase_negative;
  reg [WIDE_WIDTH-1:0] phase_magnitude;
  reg signed [ACC_WIDTH-1:0] phase;
  wire signed [DATA_WIDTH:0] extended_input = {{argument0[DATA_WIDTH-1], argument0}};
  wire [DATA_WIDTH:0] input_magnitude =
      extended_input < 0 ? -extended_input : extended_input;
  reg [2:0] pending;
  wire [28:0] doubled = {{remainder,pending[2]}};
  wire [14:0] low_diff = {{1'b0,doubled[13:0]}} - {{1'b0,PERIOD[13:0]}};
  wire [15:0] high_diff = {{1'b0,doubled[28:14]}} - {{1'b0,PERIOD[28:14]}} - {{15'b0,partial_diff[14]}};
  wire [28:0] unsigned_phase = {{1'b0,remainder}};
  wire [14:0] fold_low = {{1'b0,PERIOD[13:0]}} - {{1'b0,unsigned_phase[13:0]}};
  wire [14:0] fold_high = PERIOD[28:14] - unsigned_phase[28:14] - {{14'b0,partial_diff[14]}};
  wire upper_half = unsigned_phase >= WIDE_PI;
"""


_SERIAL_STEPS = """\
        PREPARE: begin
          remainder <= reduced_step[WIDE_WIDTH-2:0];
          input_bits <= input_bits << 1;
          if (step == REDUCTION_STEPS - 1) begin
            step <= 0;
            state <= PHASE_MAGNITUDE;
          end else step <= step + 1'b1;
        end
        PHASE_MAGNITUDE: begin
          phase_negative <= unsigned_phase == WIDE_PI || (upper_half != negative_angle);
          phase_magnitude <= upper_half ? PERIOD - unsigned_phase : unsigned_phase;
"""

# Three pending magnitude bits and 17 zeros take 20 two-edge subtractions.
# The final two edges share the borrow register for the quadrant fold.
_COMPACT_STEPS = """\
        PREPARE: begin
          if (step == 40) begin
            partial_diff <= fold_low;
            fold <= upper_half;
            phase_negative <= unsigned_phase == WIDE_PI || (upper_half != negative_angle);
            step <= 0;
            state <= PHASE_MAGNITUDE;
          end else begin
            step <= step + 1'b1;
            if (step[0]) begin
              remainder <= high_diff[15] ? doubled[27:0] : {high_diff[13:0],partial_diff[13:0]};
              pending <= pending << 1;
            end
            else partial_diff <= low_diff;
          end
        end
        PHASE_MAGNITUDE: begin
          phase_magnitude <= fold ? {fold_high,partial_diff[13:0]} : unsigned_phase;
"""


def _rotation(
    function: str, data_width: int, fraction: int, wide_pi: int, gain: int, width: int
) -> _Mode:
    """Select a rotation schedule without changing the request-to-result latency."""
    compact = (data_width, fraction) == (16, 8)
    source = "y" if function == "sin" else "x"
    if compact:
        declarations = _compact_reduction(wide_pi)
        reduction_shift = 7
        load = """\
          remainder <= {15'b0, input_magnitude[15:3]};
          pending <= input_magnitude[2:0];
"""
        reduce_phase = _COMPACT_STEPS
        dx, dy = "sx", "sy"
        result = source
    else:
        declarations = _serial_reduction(fraction + _RANGE_GUARD_BITS + 4, wide_pi)
        reduction_shift = _RANGE_GUARD_BITS - _GUARD_BITS
        load = f"""\
          input_bits <= {{input_magnitude[DATA_WIDTH-1:0], {_RANGE_GUARD_BITS}'d0}};
          remainder <= 0;
"""
        reduce_phase = _SERIAL_STEPS
        dx, dy = "shift_x", "shift_y"
        result = f"opposite_quadrant ? -{source} : {source}"
    # Quadrant reduction bounds z by 411775 in Q8.8. Every subsequent
    # micro-rotation moves toward zero by at most 205887 units.
    if compact:
        # (HALF_PI + 0.5) * 128. A negative half tie rounds toward zero.
        decision = """          opposite_quadrant <= phase_magnitude > 29'd52707264 ||
              (phase_magnitude == 29'd52707264 && !phase_negative);
"""
        quadrant = """          if (!opposite_quadrant) z <= phase[19:0];
          else if (phase_negative) z <= phase[19:0] + PI[19:0];
          else z <= phase[19:0] - PI[19:0];"""
        subtract = "{z[19:9] - angle_high - {10'd0, angle_low[9]}, angle_low[8:0]}"
        add = "{z[19:9] + angle_high + {10'd0, angle_low[9]}, angle_low[8:0]}"
    else:
        decision = ""
        quadrant = """          opposite_quadrant <= phase > HALF_PI || phase < -HALF_PI;
          if (phase > HALF_PI) z <= phase - PI;
          else if (phase < -HALF_PI) z <= phase + PI;
          else z <= phase;"""
        subtract, add = "z - micro_angle", "z + micro_angle"
    return _Mode(
        declarations=declarations
        + f"""\
  localparam PHASE_BITS = WIDE_WIDTH - {reduction_shift};
  wire signed [ACC_WIDTH-1:0] whole_phase =
      {{{{(ACC_WIDTH-PHASE_BITS){{1'b0}}}}, phase_magnitude[WIDE_WIDTH-1:{reduction_shift}]}};
  wire [{reduction_shift - 1}:0] phase_tail = phase_magnitude[{reduction_shift - 1}:0];
  localparam [{reduction_shift - 1}:0] ROUND_HALF =
      {reduction_shift}'d{1 << (reduction_shift - 1)};
  wire round_phase = phase_negative ? phase_tail > ROUND_HALF : phase_tail >= ROUND_HALF;
  // Negating (whole + round) is equivalent to ~whole + (1 - round).
  // Fold the sign into the rounding increment so only one carry chain is needed.
  wire signed [ACC_WIDTH-1:0] signed_whole = phase_negative ? ~whole_phase : whole_phase;
  wire signed [ACC_WIDTH-1:0] rounded_phase =
      signed_whole + $signed({{{{(ACC_WIDTH-1){{1'b0}}}}, phase_negative ^ round_phase}});
  wire signed [ACC_WIDTH-1:0] internal_result = {result};
""",
        accept=f"""
{load}          negative_angle <= extended_input < 0;
""",
        prepare=f"""
{reduce_phase}          state <= PHASE_ROUND;
        end
        PHASE_ROUND: begin
          phase <= rounded_phase;
{decision}          state <= QUADRANT;
        end
        QUADRANT: begin
          x <= {width}'sd{gain};
          y <= 0;
{quadrant}
          state <= ITERATE;
        end
""",
        registered_shifts=compact,
        iterate=f"""
          if (z >= 0) begin
            x <= x - {dy};
            y <= y + {dx};
            z <= {subtract};
          end else begin
            x <= x + {dy};
            y <= y - {dx};
            z <= {add};
          end
""",
    )
