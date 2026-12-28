// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reset-state check of the Benda-Herz neuron

`default_nettype none
module benda_herz_formal(input wire clk,input wire rst,input wire signed [31:0] rate_hz_q);
wire signed [31:0] adaptation_q; wire [31:0] phase_q; wire spike;
benda_herz dut(clk,rst,1'b1,rate_hz_q,adaptation_q,phase_q,spike);
`ifdef FORMAL
reg past_valid=0;
initial assume(rst);
always @(posedge clk) begin
    assume(rst); past_valid<=1;
end
// Check the post-reset state directly within the existing depth-two bound.
always @(*) begin
    if(past_valid) assert(adaptation_q==0 && phase_q==0 && !spike);
end
`endif
endmodule
`default_nettype wire
