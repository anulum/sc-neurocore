# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Support for former test_deployment.py

"""Verilog text whose resources the estimator counts."""

STUB_VERILOG = """
module sc_lif (input wire clk, input wire rst, input wire en,
               input wire signed [15:0] I_t, output wire spike_out);
    reg signed [15:0] v_reg;
    reg signed [15:0] v_rest;
    wire signed [31:0] _mul0 = v_reg * I_t;
    wire signed [31:0] _mul1 = v_rest * v_reg;
    wire signed [15:0] _t0 = (_mul0 >>> 8);
    wire signed [16:0] v_raw = v_reg + _t0 - v_rest;
    wire signed [15:0] v_next =
        (v_raw > 17'sd32767) ? 16'sd32767 :
        (v_raw < (-17'sd32768)) ? (-16'sd32768) :
        v_raw[15:0];
    assign spike_out = (v_next > 16'sd7680);
endmodule
"""
