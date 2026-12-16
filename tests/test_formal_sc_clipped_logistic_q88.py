# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal checks for the clipped logistic fast/slow map

"""Verify the two-state Q8.8 project map with unconstrained signed drives."""

from pathlib import Path

import pytest

from tests.formal_transition_support import check_transition, requires_formal_tools

_HARNESS = """
module check_transition(input clk, input rst_n, input signed [15:0] drive);
    wire signed [15:0] x, y;
    wire spike;
    sc_clipped_logistic_bursting_map dut(
        .clk(clk), .rst_n(rst_n), .I_t(drive), .spike_out(spike), .x_out(x), .y_out(y));

    // Use wide reference arithmetic. Each product is floored independently.
    wire signed [31:0] scaled = (973 * x) >>> 8;
    wire signed [15:0] factor = scaled[15:0];
    wire signed [31:0] fast = (factor * (256 - x)) >>> 8;
    wire signed [31:0] raw_x = fast - y + drive;
    wire signed [31:0] raw_y = y + ((3 * (x - 128)) >>> 8);
    wire signed [31:0] next_x = raw_x > 512 ? 512 : (raw_x < -512 ? -512 : raw_x);
    wire signed [31:0] next_y = raw_y > 32767 ? 32767 : (raw_y < -32768 ? -32768 : raw_y);

    reg valid = 0;
    reg signed [15:0] expected_x, expected_y;
    always @(posedge clk) begin
        if (!valid) assume(!rst_n);
        valid <= 1;
        expected_x <= rst_n ? next_x[15:0] : 16'sd26;
        expected_y <= rst_n ? next_y[15:0] : 16'sd0;
        if (!rst_n) begin
            assert(!spike && x == 26 && y == 0);
        end else if (valid) begin
            assert(x >= -512 && x <= 512);
            // Prove the intermediate widths instead of assuming that products fit.
            assert(scaled == factor);
            assert(fast >= -32768 && fast <= 32767);
            assert(x == expected_x);
            assert(y == expected_y);
            assert(spike == (x >= 230));
            cover(x == 229 && !spike);
            cover(x == 230 && spike);
            cover(spike && $past(rst_n && spike));
            cover(x == 512 && $past(rst_n && raw_x > 32767));
            cover(x == -512 && $past(rst_n && raw_x < -32768));
            cover(x == 26 && y == 0 && $past(valid && !rst_n) &&
                  $past(valid && rst_n && y != 0, 2));
        end
    end
endmodule
"""


@requires_formal_tools("cvc5")
@pytest.mark.parametrize("mode", ["prove", "cover"])
def test_clipped_logistic_transition(tmp_path: Path, mode: str) -> None:
    """Prove both updates and the threshold and require reachable boundary traces."""
    name = "sc_clipped_logistic_bursting_map"
    check_transition(
        tmp_path, mode, schema=name, module=name, harness=_HARNESS, solver="cvc5", witnesses=6
    )
