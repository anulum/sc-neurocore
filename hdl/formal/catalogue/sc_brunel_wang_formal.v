// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Bounded safety harness for Brunel-Wang Q16.16

`default_nettype none
module sc_brunel_wang_formal(
    input wire clk,
    input wire rst_n,
    input wire signed [31:0] s_ampa_ext_t,
    input wire signed [31:0] s_ampa_rec_t,
    input wire signed [31:0] s_nmda_rec_t,
    input wire signed [31:0] s_gaba_t
);
    localparam signed [31:0] V_REST = -32'sd4587520;
    localparam signed [31:0] V_RESET = -32'sd3604480;
    localparam signed [31:0] V_MIN = -32'sd5242880;
    localparam signed [31:0] V_MAX = 32'sd0;
    // A gate is a sum over all synapses of a kind: up to 500 in Q16.16.
    localparam signed [31:0] GATE_MAX = 32'sd32768000;
    localparam signed [31:0] REF_PERIOD = 32'sd131072;
    wire signed [31:0] v;
    wire signed [31:0] refractory;
    wire event_out;
    sc_brunel_wang uut(
        .clk(clk), .rst_n(rst_n), .s_ampa_ext_t(s_ampa_ext_t),
        .s_ampa_rec_t(s_ampa_rec_t), .s_nmda_rec_t(s_nmda_rec_t),
        .s_gaba_t(s_gaba_t), .v_out(v), .refractory_out(refractory),
        .event_out(event_out)
    );
`ifdef FORMAL
    reg past_valid = 1'b0;
    reg last_reset = 1'b0;
    reg reset_seen = 1'b0;

    // Keep every reset-first trace. One optional step before synchronous
    // reset checks the event response for every predecessor and legal input.
    // A spike sets V_RESET and REF_PERIOD. Voltage stays at V_RESET while
    // the cell is refractory.
    // The first spike at clock 2 on the drive from reset is a simulation
    // result from test_catalogue_spike_witnesses.
    always @(posedge clk) begin
        assume(s_ampa_ext_t >= 0 && s_ampa_ext_t <= GATE_MAX);
        assume(s_ampa_rec_t >= 0 && s_ampa_rec_t <= GATE_MAX);
        assume(s_nmda_rec_t >= 0 && s_nmda_rec_t <= GATE_MAX);
        assume(s_gaba_t >= 0 && s_gaba_t <= GATE_MAX);
        if (past_valid) assume(rst_n == reset_seen);
        if (!rst_n) reset_seen <= 1'b1;
        past_valid <= 1'b1;
        last_reset <= !rst_n;
        if (past_valid && last_reset) begin
            assert(v == V_REST && refractory == 0 && !event_out);
        end
        if (past_valid && rst_n) begin
            assert(v >= V_MIN && v <= V_MAX);
            assert(refractory >= 0 && refractory <= REF_PERIOD);
        end
        cover(past_valid && rst_n && event_out);
    end

    // Check the registered outputs even in the last state of the bound.
    always @* begin
        if (past_valid) begin
            if (event_out) assert(v == V_RESET && refractory == REF_PERIOD);
            if (refractory > 0) assert(v == V_RESET);
        end
    end
`endif
endmodule
`default_nettype wire
