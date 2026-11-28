// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Dense matrix layer: N_INPUTS × N_NEURONS with per-neuron

// hdl/sc_dense_matrix_layer.v
//
// Dense matrix layer: N_INPUTS × N_NEURONS with per-neuron weights.
// Each neuron j computes I_j = dot(x, W[j,:]) via stochastic bitstreams
// and integrates through an LIF neuron.
//
// Port interface uses packed buses (Verilog-2001 compatible).
// Internally unpacks via generate blocks.

`timescale 1ns / 1ps

module sc_dense_matrix_layer #(
    parameter integer N_INPUTS   = 16,
    parameter integer N_NEURONS  = 10,
    parameter integer DATA_WIDTH = 16,
    parameter integer FRACTION   = 8,
    // Encoder threshold geometry is independent of signed state/current words.
    parameter integer PROBABILITY_WIDTH = DATA_WIDTH,
    parameter [15:0] INPUT_SEED_BASE = 16'hACE1,
    parameter [15:0] WEIGHT_SEED_BASE = 16'hBEEF,
    // Explicit opt-in for compiler-bound endpoint words.
    parameter integer USE_CONSTANT_CURRENT = 0,
    parameter signed [DATA_WIDTH-1:0] CURRENT_MIN = 0,
    parameter signed [DATA_WIDTH-1:0] CURRENT_MAX = 0
)(
    input wire                                       clk,
    input wire                                       rst_n,

    // Control
    input wire                                       start_pulse,
    input wire [31:0]                                stream_len,

    // Pixel/input values — packed bus: pixel[i] at [i*PROBABILITY_WIDTH +: PROBABILITY_WIDTH]
    input wire [N_INPUTS*PROBABILITY_WIDTH-1:0]             x_input_fp,

    // Weight matrix — packed bus: W[j][i] at [(j*N_INPUTS+i)*PROBABILITY_WIDTH +: PROBABILITY_WIDTH]
    input wire [N_NEURONS*N_INPUTS*PROBABILITY_WIDTH-1:0]   weight_fp,

    // Current mapping range
    input wire [DATA_WIDTH-1:0]                      y_min_fp,
    input wire [DATA_WIDTH-1:0]                      y_max_fp,

    // Neuron parameters
    input wire [DATA_WIDTH-1:0]                      cfg_leak,
    input wire [DATA_WIDTH-1:0]                      cfg_gain,

    // Outputs
    output wire [N_NEURONS-1:0]                      spikes,
    output wire                                      step_valid,
    output reg                                       run_done,
    output reg                                       running
);

// ----------------------------------------------------------------
// Time-stepping control
// ----------------------------------------------------------------
reg [31:0] t_counter;

always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
        t_counter <= 32'b0;
        running   <= 1'b0;
        run_done  <= 1'b0;
    end else begin
        if (start_pulse && !running) begin
            running   <= 1'b1;
            run_done  <= 1'b0;
            t_counter <= 32'b0;
        end else if (running) begin
            if (t_counter == stream_len - 1) begin
                running  <= 1'b0;
                run_done <= 1'b1;
            end else begin
                t_counter <= t_counter + 1'b1;
            end
        end else begin
            run_done <= 1'b0;
        end
    end
end

assign step_valid = running;

// ----------------------------------------------------------------
// Reset always restores the declared seeds, including pulses between clocks.
// The run counter must not participate in asynchronous reseeding.
// Shared input encoders (one per pixel)
// ----------------------------------------------------------------
wire [N_INPUTS-1:0] pre_bits;

genvar i, j;
generate
    for (i = 0; i < N_INPUTS; i = i + 1) begin : IN_ENC
        sc_bitstream_encoder #(
            .DATA_WIDTH (PROBABILITY_WIDTH),
            .SEED_INIT  (INPUT_SEED_BASE + i * 7)
        ) u_enc (
            .clk     (clk),
            .rst_n   (rst_n),
            .x_value (x_input_fp[i*PROBABILITY_WIDTH +: PROBABILITY_WIDTH]),
            .t_index (32'd0),
            .bit_out (pre_bits[i])
        );
    end
endgenerate

// ----------------------------------------------------------------
// Per-neuron: weight encoders + synapses + dot-product + LIF
// ----------------------------------------------------------------
generate
    for (j = 0; j < N_NEURONS; j = j + 1) begin : NEURON
        // Weight encoders for neuron j
        wire [N_INPUTS-1:0] w_bits;
        for (i = 0; i < N_INPUTS; i = i + 1) begin : W_ENC
            sc_bitstream_encoder #(
                .DATA_WIDTH (PROBABILITY_WIDTH),
                .SEED_INIT  (WEIGHT_SEED_BASE + j * 13 * N_INPUTS + i * 13)
            ) u_w_enc (
                .clk     (clk),
                .rst_n   (rst_n),
                .x_value (weight_fp[(j*N_INPUTS + i)*PROBABILITY_WIDTH +: PROBABILITY_WIDTH]),
                .t_index (32'd0),
                .bit_out (w_bits[i])
            );
        end

        // AND synapses
        wire [N_INPUTS-1:0] post_bits;
        for (i = 0; i < N_INPUTS; i = i + 1) begin : SYN
            sc_bitstream_synapse u_syn (
                .pre_bit  (pre_bits[i]),
                .w_bit    (w_bits[i]),
                .post_bit (post_bits[i])
            );
        end

        // Dot-product → current
        wire [DATA_WIDTH-1:0] I_t_j;
        if (USE_CONSTANT_CURRENT) begin : CONSTANT_CURRENT
            sc_dense_current_lookup #(
                .N_INPUTS   (N_INPUTS),
                .DATA_WIDTH (DATA_WIDTH),
                .CURRENT_MIN(CURRENT_MIN),
                .CURRENT_MAX(CURRENT_MAX)
            ) u_dot (
                .post_bits(post_bits),
                .current  (I_t_j)
            );
        end else begin : RUNTIME_CURRENT
            sc_dotproduct_to_current #(
                .N_INPUTS  (N_INPUTS),
                .DATA_WIDTH(DATA_WIDTH)
            ) u_dot (
                .post_bits (post_bits),
                .y_min     (y_min_fp),
                .y_max     (y_max_fp),
                .I_t       (I_t_j)
            );
        end

        // LIF neuron
        wire signed [DATA_WIDTH-1:0] v_out_j;
        sc_lif_neuron #(
            .DATA_WIDTH(DATA_WIDTH),
            .FRACTION  (FRACTION)
        ) u_lif (
            .clk       (clk),
            .rst_n     (rst_n),
            .leak_k    (cfg_leak),
            .gain_k    (cfg_gain),
            .I_t       (I_t_j),
            .noise_in  ({DATA_WIDTH{1'b0}}),
            .spike_out (spikes[j]),
            .v_out     (v_out_j)
        );
    end
endgenerate

endmodule

// Each reachable population count selects a signed, elaboration-time word.
// Widen before multiplying and divide as signed integers towards zero.
module sc_dense_current_lookup #(
    parameter integer N_INPUTS = 1,
    parameter integer DATA_WIDTH = 16,
    parameter signed [DATA_WIDTH-1:0] CURRENT_MIN = 0,
    parameter signed [DATA_WIDTH-1:0] CURRENT_MAX = 0
)(
    input wire [N_INPUTS-1:0] post_bits,
    output wire signed [DATA_WIDTH-1:0] current
);
    localparam integer COUNT_WIDTH = $clog2(N_INPUTS + 1);
    localparam integer CALC_WIDTH = DATA_WIDTH + COUNT_WIDTH + 2;
    localparam signed [CALC_WIDTH-1:0] LOWER = CURRENT_MIN;
    localparam signed [CALC_WIDTH-1:0] UPPER = CURRENT_MAX;
    localparam signed [CALC_WIDTH-1:0] INPUT_COUNT = N_INPUTS;

    wire signed [DATA_WIDTH-1:0] current_by_count [0:N_INPUTS];
    genvar entry;
    generate
        for (entry = 0; entry <= N_INPUTS; entry = entry + 1) begin : TABLE_ENTRY
            localparam signed [CALC_WIDTH-1:0] COUNT = entry;
            localparam signed [CALC_WIDTH-1:0] WORD =
                LOWER + ((UPPER - LOWER) * COUNT) / INPUT_COUNT;
            assign current_by_count[entry] = WORD[DATA_WIDTH-1:0];
        end
    endgenerate

    reg [COUNT_WIDTH-1:0] population;
    integer input_index;
    always @* begin
        population = {COUNT_WIDTH{1'b0}};
        for (input_index = 0; input_index < N_INPUTS; input_index = input_index + 1)
            if (post_bits[input_index])
                population = population + 1'b1;
    end
    assign current = current_by_count[population];
endmodule
