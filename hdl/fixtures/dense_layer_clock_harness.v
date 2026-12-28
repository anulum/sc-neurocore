// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Dense layer between registers, for a routed clock

`timescale 1ns / 1ps

// A shift register feeds every input of the layer, and a register takes its
// outputs. A device then needs five pins for a layer of any size, and every path
// of the layer lies between two registers.
module dense_layer_clock_harness #(
    parameter integer N_INPUTS  = 2,
    parameter integer N_NEURONS = 2
)(
    input wire clk,
    input wire rst_n,
    input wire start_pulse,
    input wire serial_in,
    output reg parity_out
);

localparam integer FIXED_BITS = 32 + 4 * 16;
localparam integer INPUT_BITS = 16 * N_INPUTS;
localparam integer WEIGHT_BITS = 16 * N_INPUTS * N_NEURONS;
localparam integer BITS = FIXED_BITS + INPUT_BITS + WEIGHT_BITS;

reg [BITS-1:0] settings;
wire [N_NEURONS-1:0] spikes;
wire step_valid;
wire run_done;
wire running;

always @(posedge clk) begin
    settings   <= {settings[BITS-2:0], serial_in};
    parity_out <= ^{spikes, step_valid, run_done, running};
end

sc_dense_matrix_layer #(
    .N_INPUTS  (N_INPUTS),
    .N_NEURONS (N_NEURONS)
) u_layer (
    .clk         (clk),
    .rst_n       (rst_n),
    .start_pulse (start_pulse),
    .stream_len  (settings[31:0]),
    .y_min_fp    (settings[47:32]),
    .y_max_fp    (settings[63:48]),
    .cfg_leak    (settings[79:64]),
    .cfg_gain    (settings[95:80]),
    .x_input_fp  (settings[FIXED_BITS +: INPUT_BITS]),
    .weight_fp   (settings[FIXED_BITS + INPUT_BITS +: WEIGHT_BITS]),
    .spikes      (spikes),
    .step_valid  (step_valid),
    .run_done    (run_done),
    .running     (running)
);

endmodule
