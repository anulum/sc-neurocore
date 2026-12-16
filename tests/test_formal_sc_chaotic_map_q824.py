# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Chaotic map Q8.24 sampled recurrence proof

"""Check both state words and upward crossings on the generated project map."""

import math
from pathlib import Path

import pytest

from tests.formal_transition_support import check_transition, requires_formal_tools

_HARNESS = """
module check_transition(input clk, input rst_n, input signed [31:0] drive);
    wire signed [31:0] x, y;
    wire spike;
    sc_chaotic_map dut(.clk(clk), .rst_n(rst_n), .I_t(drive),
                       .x_out(x), .y_out(y), .spike_out(spike));

    localparam signed [31:0] LIMIT = 167772160, THRESHOLD = 8388608;
    wire signed [31:0] argument = x + 33554432;
    wire signed [32:0] bin_number = (argument + 33'sd268435456) >>> 21;
    wire [7:0] idx = bin_number < 0 ? 0 : (bin_number > 255 ? 255 : bin_number[7:0]);
    reg signed [31:0] gain;
    always @* case (idx)
        SIGMOID_WORDS
        default: gain = 0;
    endcase

    function signed [31:0] product;
        input signed [31:0] a, b;
        reg signed [63:0] wide;
        begin
            wide = a * b;
            product = wide >>> 24;
        end
    endfunction
    function signed [31:0] clip;
        input signed [63:0] value;
        begin
            if (value > LIMIT) clip = LIMIT;
            else if (value < -LIMIT) clip = -LIMIT;
            else clip = value[31:0];
        end
    endfunction

    wire signed [31:0] feedback = product(product(11744051, x), gain);
    wire signed [63:0] fast = feedback - y + drive;
    wire signed [63:0] slow = product(15938355, y) + product(838861, x);
    reg valid = 0;
    reg signed [31:0] expected_x, expected_y;
    reg expected_spike;
    always @(posedge clk) begin
        if (!valid) assume(!rst_n);
        valid <= 1;
        expected_x <= rst_n ? clip(fast) : 0;
        expected_y <= rst_n ? clip(slow) : 0;
        expected_spike <= rst_n && x < THRESHOLD && clip(fast) >= THRESHOLD;
        if (!rst_n) begin
            assert(x == 0 && y == 0 && !spike);
        end else if (valid) begin
            assert(x >= -LIMIT && x <= LIMIT);
            assert(y >= -LIMIT && y <= LIMIT);
            assert(x == expected_x);
            assert(y == expected_y);
            assert(spike == expected_spike);
            cover(spike && x == THRESHOLD);
            cover(!spike && x == THRESHOLD - 1);
            cover(!spike && x >= THRESHOLD && $past(rst_n && spike));
            cover(x == LIMIT && $past(rst_n && fast > 64'sd2147483647));
            cover(x == -LIMIT && $past(rst_n && fast < -64'sd2147483648));
            cover(x == 0 && y == 0 && $past(valid && !rst_n) &&
                  $past(valid && rst_n && y != 0, 2));
        end
    end
endmodule
"""


def _reference_harness() -> str:
    """Sample the logistic function at each left endpoint independently of the emitter."""
    entries = "\n".join(
        f"8'd{i}: gain = 32'sd{round((1 << 24) / (1 + math.exp((128 - i) / 8)))};"
        for i in range(256)
    )
    return _HARNESS.replace("SIGMOID_WORDS", entries)


@requires_formal_tools("cvc5")
@pytest.mark.parametrize("mode", ["prove", "cover"])
def test_chaotic_map_transition(tmp_path: Path, mode: str) -> None:
    """Check the default Q8.24 recurrence and witness both overflow directions."""
    check_transition(
        tmp_path,
        mode,
        schema="sc_chaotic_map",
        module="sc_chaotic_map",
        harness=_reference_harness(),
        witnesses=6,
        solver="cvc5",
        width=32,
        fraction=24,
        cover_depth=7,
    )
