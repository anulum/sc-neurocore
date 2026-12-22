// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Generated stochastic backpropagation SC-NIR handoff HDL
module stochastic_backprop_handoff (
    input wire clk,
    input wire rst_n,
    input wire signed [15:0] input_value,
    input wire [0:0] weight_address,
    output wire product_bit,
    output reg [31:0] product_ones,
    output wire done
);

    localparam integer SCNIR_BITSTREAM_LENGTH = 256;
    localparam integer SCNIR_STREAM_COUNT = 2;
    localparam integer SCNIR_SOURCE_MODULE_COUNT = 2;

    wire signed [15:0] weight_value;
    wire [15:0] input_threshold = {~input_value[15], input_value[14:0]};
    wire [15:0] weight_threshold = {~weight_value[15], weight_value[14:0]};
    wire input_bit;
    wire weight_bit;
    reg [31:0] cycle;

    sc_nir_weight_rom weights (
        .addr(weight_address),
        .data(weight_value)
    );
    scnir_src_000_stochastic_backprop_input input_source (
        .clk(clk),
        .rst_n(rst_n),
        .threshold(input_threshold),
        .bit_out(input_bit),
        .value(),
        .index()
    );
    scnir_src_001_stochastic_backprop_weight weight_source (
        .clk(clk),
        .rst_n(rst_n),
        .threshold(weight_threshold),
        .bit_out(weight_bit),
        .value(),
        .index()
    );

    assign product_bit = ~(input_bit ^ weight_bit);
    assign done = (cycle == SCNIR_BITSTREAM_LENGTH);

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            cycle <= 32'd0;
            product_ones <= 32'd0;
        end else if (!done) begin
            cycle <= cycle + 32'd1;
            product_ones <= product_ones + {31'd0, product_bit};
        end
    end
endmodule
