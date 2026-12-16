# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal transition checks for the Q8.8 reset LIF

"""Prove the sampled fixed-point recurrence and witness its boundary cases."""

from pathlib import Path

import pytest

from tests.formal_transition_support import check_transition, requires_formal_tools

# Compare committed public ports against an independent one-step calculation.
# Both differences and products fit in signed 32 bits for all signed input words.
_HARNESS = """
module check_transition(input clk, input rst_n, input signed [15:0] drive);
    wire signed [15:0] v;
    wire spike;
    sc_lapicque dut(.clk(clk), .rst_n(rst_n), .I_t(drive),
                    .v_out(v), .spike_out(spike));

    // dt=1, tau=20. Bin 127 gives round(256 * exprel(-1/8)) = 241.
    wire signed [31:0] difference = drive - v;
    wire signed [31:0] quotient = difference / 32'sd20;
    wire signed [31:0] update = (quotient * 32'sd241) >>> 8;
    wire signed [31:0] candidate = v + update;
    wire fire = candidate >= 32'sd256;

    reg valid = 0;
    reg expected_spike;
    reg signed [15:0] expected_v;
    always @(posedge clk) begin
        if (!valid) assume(!rst_n);
        valid <= 1;
        expected_spike <= rst_n && fire;
        expected_v <= (!rst_n || fire) ? 16'sd0 : candidate[15:0];
        if (!rst_n) begin
            assert(!spike && v == 0);
        end else if (valid) begin
            assert(spike == expected_spike);
            assert(v == expected_v);
            assert(candidate >= -32'sd32768);
            cover(spike && v == 0 && $past(rst_n && candidate == 256));
            cover(!spike && v == 255);
            cover(spike && $past(rst_n && spike));
            cover(v < 0 && difference > 32767);
            cover(!spike && v == 0 && $past(!rst_n && valid) &&
                  $past(valid && rst_n && v != 0, 2));
        end
    end
endmodule
"""


@requires_formal_tools("z3")
@pytest.mark.parametrize("mode", ["prove", "cover"])
def test_reset_lif_transition(tmp_path: Path, mode: str) -> None:
    """Require an inductive proof and reachable spike, reset and signed-drive cases."""
    check_transition(
        tmp_path,
        mode,
        schema="sc_lapicque_lif",
        module="sc_lapicque",
        harness=_HARNESS,
        solver="z3",
        witnesses=5,
    )
