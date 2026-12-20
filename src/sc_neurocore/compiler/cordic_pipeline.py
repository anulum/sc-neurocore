# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Concurrent Q8.8 CORDIC

"""Generate the two independent controllers for Q8.8 rotation."""

from __future__ import annotations

from .cordic import _CordicConstants


def _final_operands() -> str:
    """Fold rounding and quadrant sign into the last two-bit shifted operand."""
    rows = []
    for key in range(16):
        pair = (key & 3) - (4 if key & 2 else 0)
        # Complementing a coordinate biased by -513 gives its negation plus 512.
        bias = -513 if key & 8 else 512
        value = pair + (bias if key & 4 else -bias)
        literal = f"{'-' if value < 0 else ''}20'sd{abs(value)}"
        rows.append(f"      4'd{key}: operand = {literal};")
    return "\n".join(rows)


def _pipeline_body(function: str, constants: _CordicConstants) -> str:
    """Transfer a rounded phase only when the rotation controller is idle.

    The first stage takes 43 edges after acceptance and can then accept
    another word. The second takes 40 edges to produce a valid result.
    It retains the sign and quadrant until retirement, independently of
    the next reduction. A blocked handoff leaves the first stage intact.
    """
    selected, other, invert = ("y", "x", "!") if function == "sin" else ("x", "y", "")
    final = "index == ITERATIONS - 1 ? operand : "
    dx, dy = (final, "") if function == "sin" else ("", final)
    operands = _final_operands()
    # Round at half pi plus half a unit, with seven extra reduction bits.
    boundary = (constants.half_pi << 7) + 64
    pi = (constants.wide_pi + (1 << 26)) >> 27
    # After the sixth update each remaining micro-angle halves exactly.
    angles = "\n".join(
        f"              5'd{i}: micro_angle <= 22'sd{angle};"
        for i, angle in enumerate(constants.angles[1:7])
    )
    return f"""  reg [2:0] state, rotation;
  reg [4:0] index;
  reg angle_sign;
  reg [6:0] step;
  reg signed [19:0] x, y;
  reg signed [19:0] z;
  reg signed [ACC_WIDTH-1:0] micro_angle;
  // Only ITERATE consumes these shifts. Other states count beyond ITERATIONS.
  wire [4:0] shift_amount = index;
  wire signed [19:0] shift_x = x >>> shift_amount;
  wire signed [19:0] shift_y = y >>> shift_amount;

  localparam WIDE_WIDTH = 29;
  localparam signed [WIDE_WIDTH-1:0] WIDE_PI = 29'sd{pi};
  localparam [WIDE_WIDTH-1:0] PERIOD = 29'd{2 * pi};
  reg saved;
  reg [9:0] angle_high;
  reg [10:0] angle_low;
  reg signed [19:0] sx, sy;
  reg [14:0] partial_diff;
  reg reduce;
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
  wire high_above = remainder[27:14] > WIDE_PI[27:14];
  wire high_equal = remainder[27:14] == WIDE_PI[27:14];
  wire low_enough = remainder[13:0] >= WIDE_PI[13:0];
  wire upper_half = high_above || (high_equal && low_enough);
  localparam PHASE_BITS = WIDE_WIDTH - 7;
  wire signed [ACC_WIDTH-1:0] whole_phase =
      {{{{(ACC_WIDTH-PHASE_BITS){{1'b0}}}}, phase_magnitude[WIDE_WIDTH-1:7]}};
  wire [6:0] phase_tail = phase_magnitude[6:0];
  localparam [6:0] ROUND_HALF =
      7'd64;
  wire round_phase = phase_negative ? phase_tail > ROUND_HALF : phase_tail >= ROUND_HALF;
  // Negating (whole + round) is equivalent to ~whole + (1 - round).
  // Fold the sign into the rounding increment so only one carry chain is needed.
  wire signed [ACC_WIDTH-1:0] signed_whole = phase_negative ? ~whole_phase : whole_phase;
  reg phase_increment;
  wire above_quadrant = phase_magnitude[28:12] > 17'd{boundary >> 12};
  wire on_quadrant = phase_magnitude[28:12] == 17'd{boundary >> 12};
  wire above_tail = phase_magnitude[11:0] > 12'd{boundary & 4095};
  wire signed [ACC_WIDTH-1:0] internal_result = {{{{2{{{selected}[19]}}}}, {selected}}};

  wire final_add = {invert}z[19];
  wire signed [1:0] final_pair = {other}[19:18];
  reg signed [19:0] operand;
  always @* begin
    case ({{opposite_quadrant, final_add, final_pair}})
{operands}
    endcase
  end
  wire signed [ACC_WIDTH-1:0] rounded =
      (opposite_quadrant ? ~internal_result : internal_result) >>> 10;

  assign in_ready = !rst && state == IDLE;
  assign out_valid = !rst && rotation == HOLD;

  always @(posedge clk) begin
    if (rst) begin
      state <= IDLE;
      step <= 0;

    end else begin
      case (state)
        IDLE: if (in_valid) begin
          step <= 0;
          state <= PREPARE;

          remainder <= {{15'b0, input_magnitude[15:3]}};
          pending <= input_magnitude[2:0];
          negative_angle <= extended_input < 0;

        end

        PREPARE: begin
          if (step == 40) begin
            partial_diff <= fold_low;
            reduce <= upper_half;
            phase_negative <= unsigned_phase == WIDE_PI || (upper_half != negative_angle);
            step <= 0;
            state <= PHASE_MAGNITUDE;
          end else begin
            step <= step + 1'b1;
            if (step[0]) begin
              remainder <= !reduce ? doubled[27:0] : {{high_diff[13:0],partial_diff[13:0]}};
              pending <= pending << 1;
            end
            else begin
              reduce <= upper_half;
              partial_diff <= low_diff;
            end
          end
        end
        PHASE_MAGNITUDE: begin
          phase_magnitude <= reduce ? {{fold_high,partial_diff[13:0]}} : unsigned_phase;
          state <= PHASE_ROUND;
        end
        PHASE_ROUND: if (rotation == IDLE) state <= IDLE;
        default: state <= IDLE;
      endcase
    end
  end

  always @(posedge clk) begin
    if (rst) begin
      rotation <= IDLE;
      index <= 0;
      saved <= 0;
      result <= 0;
    end else begin
      case (rotation)
        IDLE: if (state == PHASE_ROUND) begin
          index <= 0;
          angle_sign <= phase_negative;
          phase <= signed_whole;
          phase_increment <= phase_negative ^ round_phase;
          opposite_quadrant <= above_quadrant || (on_quadrant &&
              (above_tail || (phase_magnitude[11:0] == 12'd{boundary & 4095} && !phase_negative)));
          rotation <= QUADRANT;
        end
        QUADRANT: begin
          micro_angle <= 22'sd{constants.angles[0]};
          x <= 20'sd{constants.inverse_gain};
          y <= 0;
          z <= phase[19:0] + (opposite_quadrant ?
              (angle_sign ? PI[19:0] : -PI[19:0]) : 20'd0) + {{19'd0, phase_increment}};
          rotation <= ITERATE;
        end

        ITERATE: begin
          if (!saved) begin
            angle_high <= micro_angle[19:10] ^ {{10{{!z[19]}}}};
            angle_low <= {{1'b0, z[9:0]}} +
                {{1'b0, micro_angle[9:0] ^ {{10{{!z[19]}}}}}} + {{10'd0, !z[19]}};
            sx <= ({dx}shift_x) ^ {{20{{z[19]}}}};
            sy <= ({dy}shift_y) ^ {{20{{!z[19]}}}};
            saved <= 1;
          end else begin
            saved <= 0;
            case (index[4:0])
{angles}
              default: micro_angle <= micro_angle >> 1;
            endcase

            y <= y + sx + {{19'd0, z[19]}};
            x <= x + sy + {{19'd0, !z[19]}};
            z <= {{z[19:10] + angle_high + {{9'd0, angle_low[10]}}, angle_low[9:0]}};

            if (index == ITERATIONS - 1) rotation <= OUTPUT_RESULT;
            else index <= index + 1'b1;
          end
        end
        OUTPUT_RESULT: begin
          if (rounded < OUTPUT_MIN) result <= OUTPUT_MIN[DATA_WIDTH-1:0];
          else if (rounded > OUTPUT_MAX) result <= OUTPUT_MAX[DATA_WIDTH-1:0];
          else result <= rounded[DATA_WIDTH-1:0];
          rotation <= HOLD;
        end
        HOLD: if (out_ready) rotation <= IDLE;
        default: rotation <= IDLE;
      endcase
    end
  end
endmodule
"""
