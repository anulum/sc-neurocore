// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Dense measurement window and per-cycle arithmetic induction

`default_nettype none

module sc_dense_matrix_layer_formal (
    input wire         clk,
    input wire         rst_n,
    input wire         start_pulse,
    input wire [47:0]  x_input_fp,
    input wire [335:0] weight_fp,
    input wire [15:0]  y_min_fp,
    input wire [15:0]  y_max_fp,
    input wire [15:0]  cfg_leak,
    input wire [15:0]  cfg_gain
);
    // The native emitter writes a constant length. Quantify over every
    // legal positive value of its 32-bit literal.
    (* anyconst *) reg [31:0] stream_len;
    always @* assume(stream_len != 0);

    wire [6:0] spikes;
    wire step_valid;
    wire run_done;
    wire running;
    wire [31:0] rtl_count; // The job connects the actual flattened counter.
    wire [32:0] next_count = {1'b0, rtl_count} + 33'd1;

    sc_dense_matrix_layer #(
        .N_INPUTS(3),
        .N_NEURONS(7),
        .DATA_WIDTH(16),
        .FRACTION(8),
        .PROBABILITY_WIDTH(16),
        .INPUT_SEED_BASE(16'hACE1),
        .WEIGHT_SEED_BASE(16'hACE2),
        .USE_CONSTANT_CURRENT(0),
        .CURRENT_MIN(0),
        .CURRENT_MAX(0)
    ) dut (
        .clk(clk), .rst_n(rst_n),
        .start_pulse(start_pulse), .stream_len(stream_len),
        .x_input_fp(x_input_fp), .weight_fp(weight_fp),
        .y_min_fp(y_min_fp), .y_max_fp(y_max_fp),
        .cfg_leak(cfg_leak), .cfg_gain(cfg_gain),
        .spikes(spikes), .step_valid(step_valid),
        .run_done(run_done), .running(running)
    );

    reg past_valid = 1'b0;
    function automatic [15:0] advance_lfsr(input [15:0] state);
        advance_lfsr = {state[14:0], ^(state & 16'hB400)};
    endfunction

    // Each observed register is connected after the exact DUT is flattened.
    // Check its transition against a one-step reference, with reset as the base.
    wire [2:0] input_samples;
    genvar column, row;
    for (column = 0; column < 3; column = column + 1) begin : INPUT_SEQUENCE
        localparam [15:0] SEED = 16'hACE1 + 16'(7 * column);
        wire [15:0] lfsr;
        wire [15:0] threshold = x_input_fp[16 * column +: 16];
        always @(posedge clk) if (past_valid) begin
            if (!rst_n)
                assert(lfsr == SEED && !input_samples[column]);
            if (rst_n && $past(rst_n)) begin
                assert(lfsr == advance_lfsr($past(lfsr)));
                assert(input_samples[column] == ($past(lfsr) < $past(threshold)));
            end
        end
    end

    for (row = 0; row < 7; row = row + 1) begin : ROW_SEQUENCE
        wire [47:0] row_weights = weight_fp[48 * row +: 48];
        wire [2:0] weight_samples;
        wire [2:0] post_samples;
        wire [1:0] rtl_ones;
        wire signed [15:0] current;
        wire signed [15:0] membrane;
        wire [31:0] refractory;

        for (column = 0; column < 3; column = column + 1) begin : WEIGHT_SEQUENCE
            localparam [15:0] SEED = 16'hACE2 + 16'(39 * row + 13 * column);
            wire [15:0] lfsr;
            wire [15:0] threshold = row_weights[16 * column +: 16];
            always @(posedge clk) if (past_valid) begin
                if (!rst_n)
                    assert(lfsr == SEED && !weight_samples[column]);
                if (rst_n && $past(rst_n)) begin
                    assert(lfsr == advance_lfsr($past(lfsr)));
                    assert(weight_samples[column] == ($past(lfsr) < $past(threshold)));
                end
            end
        end

        wire [1:0] ones = {1'b0, post_samples[0]} + {1'b0, post_samples[1]}
                        + {1'b0, post_samples[2]};
        wire signed [16:0] range = $signed({y_max_fp[15], y_max_fp})
                                 - $signed({y_min_fp[15], y_min_fp});
        wire signed [19:0] product = range * $signed({1'b0, rtl_ones});
        wire signed [19:0] scaled = product / 20'sd3;
        wire signed [15:0] mapped = y_min_fp + scaled[15:0];

        wire signed [31:0] leak_product = (16'sd0 - membrane) * $signed(cfg_leak);
        wire signed [31:0] gain_product = current * $signed(cfg_gain);
        wire signed [15:0] leak_step = leak_product >>> 8;
        wire signed [15:0] gain_step = gain_product >>> 8;
        wire signed [15:0] integrated = membrane + leak_step + gain_step;
        wire above_threshold = integrated >= 16'sd256;
        wire signed [15:0] next_membrane = above_threshold ? 16'sd0 : integrated;

        always @(posedge clk) if (past_valid) begin
            assert(post_samples == (input_samples & weight_samples));
            assert(rtl_ones == ones);
            assert(current == mapped);
            assert(refractory == 0);
            if (!rst_n)
                assert(membrane == 0 && !spikes[row]);
            if (rst_n && $past(rst_n)) begin
                assert(spikes[row] == $past(above_threshold));
                assert(membrane == $past(next_membrane));
            end
        end
    end

    always @(posedge clk) begin
        if (!past_valid) assume(!rst_n);
        past_valid <= 1'b1;
        if (past_valid) begin
            assert(step_valid == running);
            assert(!(running && run_done));
            if (!rst_n)
                assert(!running && !run_done && rtl_count == 0);
            if (running)
                assert(rtl_count < stream_len);
        end
        if (past_valid && rst_n && $past(rst_n)) begin
            if ($past(running)) begin
                if ($past(next_count) == {1'b0, stream_len}) begin
                    assert(run_done && !running);
                    assert(rtl_count == $past(rtl_count));
                end else begin
                    assert(running && !run_done);
                    assert({1'b0, rtl_count} == $past(next_count));
                end
            end else if ($past(start_pulse)) begin
                assert(running && !run_done && rtl_count == 0);
            end else begin
                assert(!running && !run_done);
                assert(rtl_count == $past(rtl_count));
            end
        end
        if (past_valid && rst_n) begin
            cover(run_done && stream_len == 1);
            cover(spikes[0] != spikes[6]);
            cover(run_done && stream_len > 1);
            cover(running && stream_len == 32'hffff_ffff);
        end
    end
endmodule

`default_nettype wire
