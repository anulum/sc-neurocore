// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Generated stochastic backpropagation SC-NIR handoff HDL
// Auto-generated weight ROM: sc_nir_weight_rom
// SC-NeuroCore: 1×2 synaptic weights

module sc_nir_weight_rom (
    input  wire [0:0] addr,
    output reg  signed [15:0] data
);

    always @(*) begin
        case (addr)
            1'd0: data = 16'sh4666;
            1'd1: data = 16'shd333;
            default: data = 16'sd0;
        endcase
    end

endmodule
