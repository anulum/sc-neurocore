// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Formal Verification for SC Dense Layer Core

`default_nettype none

module sc_dense_layer_core_formal (
    input wire        clk,
    input wire        rst_n,
    input wire        start_pulse,
    input wire [31:0] stream_len,
    input wire [47:0] x_input_fp,   // 3 * 16
    input wire [47:0] weight_fp,    // 3 * 16
    input wire [15:0] y_min_fp,
    input wire [15:0] y_max_fp,
    input wire [15:0] cfg_leak,
    input wire [15:0] cfg_gain
);

    wire [15:0] I_t;
    wire [4:0]  spikes;
    wire        step_valid;
    wire        run_done;
    wire        running;
    wire [31:0] t_counter;

    sc_dense_layer_core #(
        .N_INPUTS(3),
        .N_NEURONS(5),
        .DATA_WIDTH(16)
    ) uut (
        .clk(clk),
        .rst_n(rst_n),
        .start_pulse(start_pulse),
        .stream_len(stream_len),
        .x_input_fp(x_input_fp),
        .weight_fp(weight_fp),
        .y_min_fp(y_min_fp),
        .y_max_fp(y_max_fp),
        .cfg_leak(cfg_leak),
        .cfg_gain(cfg_gain),
        .I_t(I_t),
        .spikes(spikes),
        .step_valid(step_valid),
        .run_done(run_done),
        .running(running),
        .formal_t_counter(t_counter)
    );

`ifdef FORMAL
    reg past_valid = 1'b0;
    wire start = start_pulse && !running;
    wire finish = running && t_counter == stream_len - 32'd1;
    wire advance = running && !finish;
    wire [31:0] next_counter = start ? 32'd0 : t_counter + {31'd0, advance};

    // The recurrence uses the length on each edge. With a fixed positive
    // length, the counter runs from zero through length minus one.
    always @(posedge clk) begin
        if (!past_valid)
            assume(!rst_n);
        past_valid <= 1'b1;
    end

    always @* assert(step_valid == running);

    always @(posedge clk) begin
        if (past_valid) begin
            if (!rst_n || !$past(rst_n)) begin
                assert(t_counter == 32'd0);
                assert(!running && !run_done);
            end else begin
                assert(t_counter == $past(next_counter));
                assert(running == $past(start || advance));
                assert(run_done == $past(finish));
            end
        end
    end

    always @(posedge clk) begin
        if (past_valid && rst_n && $past(rst_n)) begin
            cover(running && !run_done);
            cover(run_done && !running);
        end
    end
`endif

endmodule
