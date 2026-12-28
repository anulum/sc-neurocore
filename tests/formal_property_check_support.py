# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Small designs and checkers for the property proofs

"""Verilog designs and checker modules on which the property runner is tried."""

from __future__ import annotations

import pytest

from sc_neurocore.compiler.formal_property_check import formal_tools_available

needs_formal = pytest.mark.skipif(
    not formal_tools_available(),
    reason="sby, yosys and z3 are not all on PATH; the test jobs of CI install them",
)

CAP_RTL = """`timescale 1ns/1ps
module cap(input wire clk, output wire [3:0] c_o);
    reg [3:0] c = 4'd0;
    always @(posedge clk) c <= c + 4'd1;
    assign c_o = c;
`ifdef FORMAL
    cap_sva sva_i (.clk(clk), .c(c));
`endif
endmodule
"""
CAP_SVA = """`timescale 1ns/1ps
module cap_sva(input logic clk, input logic [3:0] c);
    always @(posedge clk) assert (c <= 4'd15);
endmodule
"""
BAD_RTL = CAP_RTL.replace("cap", "bad")
BAD_SVA = """`timescale 1ns/1ps
module bad_sva(input logic clk, input logic [3:0] c);
    always @(posedge clk) assert (c < 4'd5);
endmodule
"""
ACC_RTL = """`timescale 1ns/1ps
module acc(input wire clk, input wire [9:0] step, output wire [9:0] acc_o, output wire [4:0] sc_o);
    reg [9:0] acc = 10'd0;
    reg [4:0] sc = 5'd0;
    always @(posedge clk) if (sc < 5'd16) begin acc <= acc + step; sc <= sc + 5'd1; end
    assign acc_o = acc;
    assign sc_o = sc;
`ifdef FORMAL
    acc_sva sva_i (.clk(clk), .step(step), .acc(acc), .sc(sc));
`endif
endmodule
"""
ACC_SVA_STRONG = """`timescale 1ns/1ps
module acc_sva(input logic clk, input logic [9:0] step, input logic [9:0] acc, input logic [4:0] sc);
    always @(posedge clk) begin
        assume (step <= 10'd8);
        assert (acc <= sc * 8);
        assert (sc <= 5'd16);
        assert (acc <= 10'd128);
    end
endmodule
"""
ACC_SVA_WEAK = """`timescale 1ns/1ps
module acc_sva(input logic clk, input logic [9:0] step, input logic [9:0] acc, input logic [4:0] sc);
    always @(posedge clk) begin
        assume (step <= 10'd8);
        assert (acc <= 10'd128);
    end
endmodule
"""
