// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Formal properties for sc_rstdp_synapse

// Two instances see the same clock and reset and arbitrary spikes and rewards:
// the default one, and one of 8 bits whose eligibility reaches both its limits.
// For every input sequence (unbounded, task prove, k-induction):
// P0. Reset gives the initial weight and clears everything else.
// P1. A trace loses the fraction 1/2**TRACE_SHIFT of itself, rounded up, gains
//     1.0 with its spike, and never leaves [0, 2**TRACE_SHIFT].
// P2. The eligibility loses the fraction 1/2**ELIG_SHIFT of its size, rounded
//     up, whatever its sign. A post spike adds A_PLUS times the pre trace and a
//     pre spike takes A_MINUS times the post trace, both in one clock if both
//     come. The sum stops at the ends of the register.
// P3. Without spikes an eligibility other than zero comes closer to zero and
//     never changes its sign, so it ends there.
// P4. The weight changes by reward times eligibility, with the lost bits taken
//     from the size of the product, and stays in [0, W_MAX].
// P5. A weight never moves against the sign of reward times eligibility, and
//     it holds if one of them is zero.
// P6. A pre spike outputs the weight of its clock; current_out holds otherwise.
// The losses are written as subtractions here, not as the products of the RTL.

module rstdp_synapse_checks #(
    parameter DATA_WIDTH = 16,
    parameter FRACTION = 8,
    parameter TRACE_SHIFT = 4,
    parameter ELIG_SHIFT = 5,
    parameter [DATA_WIDTH-1:0] W_MAX = 16'h7F00,
    parameter [DATA_WIDTH-1:0] W_INIT = 16'h0100,
    parameter [DATA_WIDTH-1:0] A_PLUS = 3,
    parameter [DATA_WIDTH-1:0] A_MINUS = 4
)(
    input wire clk,
    input wire rst_n,
    input wire past_valid,
    input wire pre_spike,
    input wire post_spike,
    input wire signed [DATA_WIDTH-1:0] reward
);
    localparam ELIG_WIDTH = DATA_WIDTH + FRACTION;
    localparam WIDTH = ELIG_WIDTH + DATA_WIDTH + 3;
    localparam signed [WIDTH-1:0] ONE = 1 << FRACTION;
    localparam signed [WIDTH-1:0] ELIG_MAX = (1 << (ELIG_WIDTH - 1)) - 1;

    wire signed [DATA_WIDTH-1:0] weight, current_out, eligibility, pre_trace, post_trace;
    wire signed [ELIG_WIDTH-1:0] elig;
    wire current_valid;

    sc_rstdp_synapse #(
        .DATA_WIDTH(DATA_WIDTH),
        .FRACTION(FRACTION),
        .W_MAX(W_MAX),
        .W_INIT(W_INIT),
        .TRACE_DECAY((1 << FRACTION) - (1 << (FRACTION - TRACE_SHIFT))),
        .ELIG_DECAY((1 << FRACTION) - (1 << (FRACTION - ELIG_SHIFT))),
        .A_PLUS(A_PLUS),
        .A_MINUS(A_MINUS)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .pre_spike(pre_spike),
        .post_spike(post_spike),
        .reward(reward),
        .formal_pre_trace(pre_trace),
        .formal_post_trace(post_trace),
        .formal_eligibility(elig),
        .weight(weight),
        .current_out(current_out),
        .current_valid(current_valid),
        .eligibility(eligibility)
    );

    function signed [WIDTH-1:0] size(input signed [WIDTH-1:0] value);
        size = value < 0 ? -value : value;
    endfunction

    // The value without its share of 1/2**bits, the share rounded up.
    function signed [WIDTH-1:0] fade(input signed [WIDTH-1:0] value, input integer bits);
        reg signed [WIDTH-1:0] left;
        begin
            left = size(value) - ((size(value) + (1 << bits) - 1) >>> bits);
            fade = value < 0 ? -left : left;
        end
    endfunction

    function signed [WIDTH-1:0] bound(
        input signed [WIDTH-1:0] value, input signed [WIDTH-1:0] low, input signed [WIDTH-1:0] high
    );
        bound = value > high ? high : value < low ? low : value;
    endfunction

    reg signed [WIDTH-1:0] want_pre, want_post, want_elig, want_weight, product, change;
    reg signed [WIDTH-1:0] old_elig, old_weight, old_product;
    reg signed [DATA_WIDTH-1:0] old_current;
    reg old_pre, old_post, old_rst_n;

    always @(*) begin
        product = reward * elig;
        change = size(product) >>> (2 * FRACTION);
    end

    always @(posedge clk) begin
        want_pre <= fade(pre_trace, TRACE_SHIFT) + (pre_spike ? ONE : 0);
        want_post <= fade(post_trace, TRACE_SHIFT) + (post_spike ? ONE : 0);
        want_elig <= bound(fade(elig, ELIG_SHIFT)
            + (post_spike ? pre_trace * $signed({1'b0, A_PLUS}) : 0)
            - (pre_spike ? post_trace * $signed({1'b0, A_MINUS}) : 0), -ELIG_MAX, ELIG_MAX);
        want_weight <= bound(product < 0 ? weight - change : weight + change,
            0, $signed({1'b0, W_MAX}));
        old_elig <= elig;
        old_weight <= weight;
        old_product <= product;
        old_current <= current_out;
        old_pre <= pre_spike;
        old_post <= post_spike;
        old_rst_n <= rst_n;
    end

    always @(*) begin
        if (past_valid) begin
            a_trace_range: assert(pre_trace >= 0 && pre_trace <= (ONE <<< TRACE_SHIFT)
                && post_trace >= 0 && post_trace <= (ONE <<< TRACE_SHIFT));
            a_elig_range: assert(elig >= -ELIG_MAX && elig <= ELIG_MAX);
            a_weight_range: assert(weight >= 0 && weight <= $signed({1'b0, W_MAX}));
            a_shown: assert(eligibility
                == (elig < 0 ? -(size(elig) >>> FRACTION) : size(elig) >>> FRACTION));
            if (!rst_n || !old_rst_n)
                a_reset: assert(weight == W_INIT && pre_trace == 0 && post_trace == 0
                    && elig == 0 && current_out == 0 && !current_valid);
            else begin
                a_traces: assert(pre_trace == want_pre && post_trace == want_post);
                a_elig: assert(elig == want_elig);
                a_weight: assert(weight == want_weight);
                if (!old_pre && !old_post)
                    a_fades: assert(old_elig == 0 ? elig == 0 : old_elig > 0
                        ? elig >= 0 && elig < old_elig : elig <= 0 && elig > old_elig);
                a_direction: assert(old_product == 0 ? weight == old_weight : old_product > 0
                    ? weight >= old_weight : weight <= old_weight);
                a_current: assert(current_valid == old_pre
                    && current_out == (old_pre ? old_weight : old_current));
            end
        end
    end

`ifdef COVER
    // The situations that the assertions above speak about do happen.
    reg was_negative = 0;
    reg was_highest = 0;
    reg was_lowest = 0;
    always @(posedge clk)
        if (!rst_n) begin
            was_negative <= 0;
            was_highest <= 0;
            was_lowest <= 0;
        end else begin
            was_negative <= was_negative || elig < 0;
            was_highest <= was_highest || elig == ELIG_MAX;
            was_lowest <= was_lowest || elig == -ELIG_MAX;
        end
    always @(*) if (past_valid && rst_n && old_rst_n) begin
        c_potentiation: cover(old_product > 0 && weight > old_weight);
        c_depression: cover(old_product < 0 && weight < old_weight);
        c_maximum: cover(weight == W_MAX && old_weight != W_MAX);
        c_zero: cover(weight == 0 && old_weight != 0);
        c_both: cover(old_pre && old_post && elig != 0 && old_elig == 0);
        c_forgotten: cover(was_negative && elig == 0);
        if (DATA_WIDTH < 16) begin
            c_highest: cover(was_highest && elig == 0);
            c_lowest: cover(was_lowest && elig == 0);
        end
    end
`endif
endmodule

module rstdp_synapse_formal (
    input wire clk
);
    (* anyseq *) reg rst_n;
    (* anyseq *) reg pre_spike;
    (* anyseq *) reg post_spike;
    (* anyseq *) reg signed [15:0] reward;
    reg past_valid = 0;

    always @(posedge clk) past_valid <= 1;
    // Reset is active in the first clock and may come again at any time.
    always @(*) if (!past_valid) assume(!rst_n);

`ifndef COVER
    rstdp_synapse_checks wide (
        .clk(clk),
        .rst_n(rst_n),
        .past_valid(past_valid),
        .pre_spike(pre_spike),
        .post_spike(post_spike),
        .reward(reward)
    );
`endif

    rstdp_synapse_checks #(
        .DATA_WIDTH(8),
        .FRACTION(4),
        .TRACE_SHIFT(2),
        .ELIG_SHIFT(1),
        .W_MAX(8'h60),
        .W_INIT(8'h10),
        .A_PLUS(8'd40),
        .A_MINUS(8'd41)
    ) narrow (
        .clk(clk),
        .rst_n(rst_n),
        .past_valid(past_valid),
        .pre_spike(pre_spike),
        .post_spike(post_spike),
        .reward(reward[7:0])
    );
endmodule
