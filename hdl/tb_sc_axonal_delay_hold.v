// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// Check all legal offsets on the same stream. Bit d is the delay of d accepted steps.
`timescale 1ns / 1ps

module tb_sc_axonal_delay_hold;
    reg clk = 0;
    reg rst_n = 1;
    reg request_reset, step_en, spike_in;
    reg next_enable, next_spike;
    wire [30:0] spikes;
    integer stimulus, result, cycle;
    genvar d;
    generate
        for (d = 0; d < 31; d = d + 1) begin : delays
            localparam [4:0] OFFSET = d;
            sc_axonal_delay #(.USE_STEP_ENABLE(1)) dut (
                .clk(clk), .rst_n(rst_n), .spike_in(spike_in),
                .read_offset(OFFSET), .spike_out(spikes[d]), .step_en(step_en)
            );
        end
    endgenerate

    initial begin
        stimulus = $fopen("steps.txt", "r");
        result = $fopen("taps.txt", "w");
        if (stimulus == 0 || result == 0) $fatal(1, "Cannot open delay traces");
        // Establish a known state even for the synchronous-reset control.
        #1 rst_n = 0;
        #1 clk = 1;
        #1 clk = 0;
        #1 rst_n = 1;
        cycle = 0;
        while ($fscanf(stimulus, "%b %b %b", request_reset, next_enable, next_spike) == 3) begin
            step_en = next_enable;
            spike_in = next_spike;
            #1;
            if (request_reset) begin
                rst_n = 0;
                #1 rst_n = 1;
            end
            // Sample before the write edge. Tap zero follows spike_in even on hold.
            #1 $fdisplay(result, "%0d %0d", cycle, spikes);
            #1 clk = 1;
            #1 clk = 0;
            cycle = cycle + 1;
        end
        $fclose(stimulus);
        $fclose(result);
        $finish;
    end
endmodule
