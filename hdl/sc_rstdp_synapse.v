// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reward-modulated STDP synapse for on-chip learning
//
// Three-factor rule: spike timing writes an eligibility trace, and a global
// reward turns that trace into a change of the weight. A positive reward
// follows the trace, a negative one goes against it. No host is needed.
//
// With F = FRACTION, >>> as the floor of a shift and round0 as a shift that
// rounds towards zero, every clock computes from the values at its start:
//   trace'       = clamp(((trace * TRACE_DECAY) >>> F) + spike * (1 << F),
//                        0, signed_max)                 for pre and post
//   eligibility' = saturate(round0(eligibility * ELIG_DECAY, F)
//                  + post_spike * A_PLUS * pre_trace
//                  - pre_spike * A_MINUS * post_trace)
//   weight'      = clamp(weight + round0(reward * eligibility, 2F), 0, W_MAX)
//
// The register of the eligibility has 2F fraction bits. An amplitude of 0.01
// is only 3 units of Q8.8; with F fraction bits it would be gone after three
// clocks, whatever ELIG_DECAY says. Rounding towards zero treats potentiation
// and depression alike, and with ELIG_DECAY below 1.0 both end at zero.
// Simultaneous spikes add both contributions, and neither sees the spike of
// its own clock. The port eligibility shows the register with F fraction bits.
// A pre spike outputs the weight at the start of its clock; current_out holds
// while current_valid is low.
//
// reward is signed. All parameters are unsigned numbers with F fraction bits.
// Require DATA_WIDTH >= 2, 0 <= FRACTION < DATA_WIDTH and W_MAX no greater
// than the largest positive signed value; W_INIT is limited to W_MAX.

module sc_rstdp_synapse #(
    parameter DATA_WIDTH = 16,
    parameter FRACTION = 8,
    parameter [DATA_WIDTH-1:0] W_MAX = 16'h7F00,       // 127.0 in Q8.8
    parameter [DATA_WIDTH-1:0] W_INIT = 16'h0100,      // 1.0
    parameter [DATA_WIDTH-1:0] TRACE_DECAY = 16'h00F0, // 0.9375 per clock
    parameter [DATA_WIDTH-1:0] ELIG_DECAY = 16'h00F8,  // 0.96875 per clock
    parameter [DATA_WIDTH-1:0] A_PLUS = 16'h0003,      // about 0.012
    parameter [DATA_WIDTH-1:0] A_MINUS = 16'h0004      // about 0.016
)(
    input wire clk,
    input wire rst_n,
    input wire pre_spike,
    input wire post_spike,
    input wire signed [DATA_WIDTH-1:0] reward,
`ifdef FORMAL
    output wire signed [DATA_WIDTH-1:0] formal_pre_trace,
    output wire signed [DATA_WIDTH-1:0] formal_post_trace,
    output wire signed [DATA_WIDTH+FRACTION-1:0] formal_eligibility,
`endif
    output reg signed [DATA_WIDTH-1:0] weight,
    output reg signed [DATA_WIDTH-1:0] current_out,
    output reg current_valid,
    output wire signed [DATA_WIDTH-1:0] eligibility
);
    localparam ELIG_WIDTH = DATA_WIDTH + FRACTION;
    // Holds every product below, the sum of three of them and its sign.
    localparam ACC_WIDTH = ELIG_WIDTH + DATA_WIDTH + 3;
    localparam signed [ACC_WIDTH-1:0] ZERO = 0;
    localparam signed [ACC_WIDTH-1:0] TRACE_MAX = (ZERO + 1 <<< (DATA_WIDTH - 1)) - 1;
    localparam signed [ACC_WIDTH-1:0] ELIG_MAX = (ZERO + 1 <<< (ELIG_WIDTH - 1)) - 1;
    localparam signed [ACC_WIDTH-1:0] TRACE_BUMP = ZERO + 1 <<< FRACTION;
    localparam signed [ACC_WIDTH-1:0] WEIGHT_MAX = {{ACC_WIDTH-DATA_WIDTH{1'b0}}, W_MAX};

    reg signed [DATA_WIDTH-1:0] pre_trace;
    reg signed [DATA_WIDTH-1:0] post_trace;
    reg signed [ELIG_WIDTH-1:0] elig;

    function signed [ACC_WIDTH-1:0] clamp;
        input signed [ACC_WIDTH-1:0] value;
        input signed [ACC_WIDTH-1:0] low;
        input signed [ACC_WIDTH-1:0] high;
        clamp = value < low ? low : value > high ? high : value;
    endfunction

    // A shift that rounds towards zero: negative values get all lost bits added first.
    function signed [ACC_WIDTH-1:0] round0;
        input signed [ACC_WIDTH-1:0] value;
        input integer bits;
        round0 = (value < 0 ? value + (ZERO + 1 <<< bits) - 1 : value) >>> bits;
    endfunction

    // A leading zero keeps every bit of an unsigned parameter in a signed product.
    wire signed [ACC_WIDTH-1:0] pre_decayed = pre_trace * $signed({1'b0, TRACE_DECAY});
    wire signed [ACC_WIDTH-1:0] post_decayed = post_trace * $signed({1'b0, TRACE_DECAY});
    wire signed [ACC_WIDTH-1:0] elig_decayed = elig * $signed({1'b0, ELIG_DECAY});
    wire signed [ACC_WIDTH-1:0] potentiation = pre_trace * $signed({1'b0, A_PLUS});
    wire signed [ACC_WIDTH-1:0] depression = post_trace * $signed({1'b0, A_MINUS});
    wire signed [ACC_WIDTH-1:0] rewarded = reward * elig;

    wire signed [ACC_WIDTH-1:0] pre_next =
        clamp((pre_decayed >>> FRACTION) + (pre_spike ? TRACE_BUMP : ZERO), ZERO, TRACE_MAX);
    wire signed [ACC_WIDTH-1:0] post_next =
        clamp((post_decayed >>> FRACTION) + (post_spike ? TRACE_BUMP : ZERO), ZERO, TRACE_MAX);
    wire signed [ACC_WIDTH-1:0] elig_next = clamp(
        round0(elig_decayed, FRACTION)
            + (post_spike ? potentiation : ZERO) - (pre_spike ? depression : ZERO),
        -ELIG_MAX, ELIG_MAX);
    wire signed [ACC_WIDTH-1:0] weight_next =
        clamp({{ACC_WIDTH-DATA_WIDTH{1'b0}}, weight} + round0(rewarded, 2 * FRACTION),
              ZERO, WEIGHT_MAX);
    wire signed [ACC_WIDTH-1:0] elig_shown =
        round0({{ACC_WIDTH-ELIG_WIDTH{elig[ELIG_WIDTH-1]}}, elig}, FRACTION);

    assign eligibility = elig_shown[DATA_WIDTH-1:0];
`ifdef FORMAL
    assign formal_pre_trace = pre_trace;
    assign formal_post_trace = post_trace;
    assign formal_eligibility = elig;
`endif

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            weight <= W_INIT > W_MAX ? W_MAX : W_INIT;
            pre_trace <= {DATA_WIDTH{1'b0}};
            post_trace <= {DATA_WIDTH{1'b0}};
            elig <= {ELIG_WIDTH{1'b0}};
            current_out <= {DATA_WIDTH{1'b0}};
            current_valid <= 1'b0;
        end else begin
            pre_trace <= pre_next[DATA_WIDTH-1:0];
            post_trace <= post_next[DATA_WIDTH-1:0];
            elig <= elig_next[ELIG_WIDTH-1:0];
            weight <= weight_next[DATA_WIDTH-1:0];
            current_valid <= pre_spike;
            if (pre_spike)
                current_out <= weight;
        end
    end
endmodule
