// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Reset-state check of the McKean neuron

`default_nettype none
module mckean_formal(input wire clk,input wire rst_n,input wire signed [63:0] current_t);
wire signed [63:0] v,w;wire event_out;
mckean uut(.clk(clk),.rst_n(rst_n),.current_t(current_t),.v_out(v),.w_out(w),.event_out(event_out));
`ifdef FORMAL
reg past_valid=0;
initial assume(!rst_n);
always @(posedge clk) begin
    assume(!rst_n);past_valid<=1;
end
// Check the post-reset state directly; a second registered enable would
// postpone the first check beyond the existing depth-two bound.
always @(*) begin
    if(past_valid) assert(v==0&&w==0&&!event_out);
end
`endif
endmodule
`default_nettype wire
