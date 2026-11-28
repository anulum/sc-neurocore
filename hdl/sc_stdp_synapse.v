// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

// SC-NeuroCore — On-chip STDP synapse: runtime weight adaptation on FPGA
//
// LTP: post spike arrives while the entry pre trace is active.
// LTD: pre spike arrives while the entry post trace is active.
//
// All magnitudes use unsigned Q(DATA_WIDTH-FRACTION).FRACTION parameters;
// stored traces and weights are nonnegative signed DATA_WIDTH-bit values.
// Require DATA_WIDTH >= 2, 0 <= FRACTION < DATA_WIDTH, and W_MAX no greater
// than the maximum signed positive value. TRACE_DECAY normally lies between
// zero and 1 << FRACTION; trace saturation also bounds larger coefficients.
//
// At each clock, using traces from entry to the clock:
//   delta = post_spike * ((A_PLUS * pre_trace) >> FRACTION)
//         - pre_spike * ((A_MINUS * post_trace) >> FRACTION)
//   weight' = clamp(weight + delta, 0, W_MAX)
//   trace' = clamp(((trace * TRACE_DECAY) >> FRACTION)
//                  + spike * (1 << FRACTION), 0, signed_max)
// Each product is shifted separately, rounding nonnegative values down.
// Simultaneous spikes use one net delta, excluding this clock's trace bumps.
// A pre spike outputs the entry weight; current_out holds when invalid.

module sc_stdp_synapse #(
    parameter DATA_WIDTH = 16,
    parameter FRACTION = 8,
    parameter [DATA_WIDTH-1:0] W_MAX = 16'h7F00,
    parameter [DATA_WIDTH-1:0] TRACE_DECAY = 16'h00F0,
    parameter [DATA_WIDTH-1:0] A_PLUS = 16'h0003,
    parameter [DATA_WIDTH-1:0] A_MINUS = 16'h0004
)(
    input wire clk,
    input wire rst_n,
    input wire pre_spike,
    input wire post_spike,
    output reg signed [DATA_WIDTH-1:0] weight,
    output reg signed [DATA_WIDTH-1:0] current_out,
    output reg current_valid
);
    localparam ACC_WIDTH = 2*DATA_WIDTH+2;
    localparam [DATA_WIDTH-1:0] TRACE_MAX = {1'b0, {DATA_WIDTH-1{1'b1}}};
    localparam [DATA_WIDTH-1:0] TRACE_BUMP = {{DATA_WIDTH-1{1'b0}}, 1'b1} << FRACTION;

    reg signed [DATA_WIDTH-1:0] pre_trace;
    reg signed [DATA_WIDTH-1:0] post_trace;

    // Explicit positive coefficient extensions preserve every parameter bit.
    wire signed [ACC_WIDTH-1:0] pre_decay_full = pre_trace * $signed({1'b0, TRACE_DECAY});
    wire signed [ACC_WIDTH-1:0] post_decay_full = post_trace * $signed({1'b0, TRACE_DECAY});
    wire signed [ACC_WIDTH-1:0] ltp_full = pre_trace * $signed({1'b0, A_PLUS});
    wire signed [ACC_WIDTH-1:0] ltd_full = post_trace * $signed({1'b0, A_MINUS});
    wire signed [ACC_WIDTH-1:0] delta_ltp = ltp_full >>> FRACTION;
    wire signed [ACC_WIDTH-1:0] delta_ltd = ltd_full >>> FRACTION;

    wire signed [ACC_WIDTH-1:0] pre_next = (pre_decay_full >>> FRACTION)
        + (pre_spike ? $signed({1'b0, TRACE_BUMP}) : {ACC_WIDTH{1'b0}});
    wire signed [ACC_WIDTH-1:0] post_next = (post_decay_full >>> FRACTION)
        + (post_spike ? $signed({1'b0, TRACE_BUMP}) : {ACC_WIDTH{1'b0}});
    wire signed [ACC_WIDTH-1:0] weight_next = $signed({1'b0, weight})
        + (post_spike ? delta_ltp : {ACC_WIDTH{1'b0}})
        - (pre_spike ? delta_ltd : {ACC_WIDTH{1'b0}});

    function [DATA_WIDTH-1:0] saturate_trace;
        input signed [ACC_WIDTH-1:0] value;
        begin
            if (value < 0)
                saturate_trace = {DATA_WIDTH{1'b0}};
            else if (value > $signed({1'b0, TRACE_MAX}))
                saturate_trace = TRACE_MAX;
            else
                saturate_trace = value[DATA_WIDTH-1:0];
        end
    endfunction

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight <= TRACE_BUMP > W_MAX ? W_MAX : TRACE_BUMP;
            pre_trace <= {DATA_WIDTH{1'b0}};
            post_trace <= {DATA_WIDTH{1'b0}};
            current_out <= {DATA_WIDTH{1'b0}};
            current_valid <= 1'b0;
        end else begin
            pre_trace <= saturate_trace(pre_next);
            post_trace <= saturate_trace(post_next);
            if (weight_next < 0)
                weight <= {DATA_WIDTH{1'b0}};
            else if (weight_next > $signed({1'b0, W_MAX}))
                weight <= W_MAX;
            else
                weight <= weight_next[DATA_WIDTH-1:0];

            current_valid <= pre_spike;
            if (pre_spike)
                current_out <= weight;
        end
    end
endmodule
