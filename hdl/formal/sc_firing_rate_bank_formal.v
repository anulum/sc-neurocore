// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Formal Verification for SC Firing Rate Bank

`default_nettype none

module sc_firing_rate_bank_formal (
    input wire        clk,
    input wire        rst_n,
    input wire [6:0]  spikes,
    input wire        step_valid,
    input wire        run_active,
    input wire        run_done,
    input wire [31:0] SCALE_Q16
);

    reg past_valid = 1'b0;
    wire capture_rate = run_done && !run_active;

    // Establish the reset state. Spikes, control and scale stay symbolic.
    always @(posedge clk) begin
        if (!past_valid)
            assume(!rst_n);
        past_valid <= 1'b1;
    end

    genvar bank, lane;
    generate for (bank = 0; bank < 2; bank = bank + 1) begin: WIDTHS
        // The standalone bank defaults to 16 bits. The AXI wrapper uses 32.
        localparam integer COUNT_WIDTH = bank == 0 ? 16 : 32;
        wire [31:0] rates [0:6];
        wire [7*COUNT_WIDTH-1:0] accumulators;

        sc_firing_rate_bank #(
            .N_NEURONS(7),
            .CNT_WIDTH(COUNT_WIDTH),
            .SCALE_WIDTH(32)
        ) uut (
            .clk(clk),
            .rst_n(rst_n),
            .spikes(spikes),
            .step_valid(step_valid),
            .run_active(run_active),
            .run_done(run_done),
            .SCALE_Q16(SCALE_Q16),
            .rate_q16(rates),
            .formal_accumulators(accumulators)
        );

        for (lane = 0; lane < 7; lane = lane + 1) begin: LANES
            wire [COUNT_WIDTH-1:0] count = accumulators[lane*COUNT_WIDTH +: COUNT_WIDTH];
            wire increment = run_active && step_valid && spikes[lane];
            wire [COUNT_WIDTH-1:0] next_count = capture_rate ? {COUNT_WIDTH{1'b0}} :
                count + {{(COUNT_WIDTH-1){1'b0}}, increment};
            // The visible rate is the low word of the unsigned product.
            wire [31:0] scaled_rate = count * SCALE_Q16;
            wire [31:0] next_rate = capture_rate ? scaled_rate : rates[lane];

            always @(posedge clk) begin
                if (past_valid) begin
                    if (!rst_n || !$past(rst_n)) begin
                        assert(count == 0);
                        assert(rates[lane] == 0);
                    end else begin
                        assert(count == $past(next_count));
                        assert(rates[lane] == $past(next_rate));
                    end
                end
            end
        end

        always @(posedge clk) begin
            if (past_valid && rst_n && $past(rst_n)) begin
                cover(accumulators[COUNT_WIDTH-1:0] != 0);
                cover($past(capture_rate) && rates[0] != 0);
            end
        end
    end endgenerate

endmodule
