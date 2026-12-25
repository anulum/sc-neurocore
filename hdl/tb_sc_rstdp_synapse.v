// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Source/config provenance header

// SC-NeuroCore — Testbench for sc_rstdp_synapse (reward-modulated STDP)
//
// Five checks with larger amplitudes than the default ones. The first check
// that fails ends the simulation with $fatal, so that vvp returns an error.

`timescale 1ns / 1ps

module tb_sc_rstdp_synapse;
    reg clk = 0;
    reg rst_n = 1;
    reg pre_spike = 0;
    reg post_spike = 0;
    reg signed [15:0] reward = 0;
    wire signed [15:0] weight;
    wire signed [15:0] current_out;
    wire current_valid;
    wire signed [15:0] eligibility;
    integer checks = 0;

    sc_rstdp_synapse #(
        .A_PLUS(16'h0010),
        .A_MINUS(16'h0010)
    ) uut (
        .clk(clk),
        .rst_n(rst_n),
        .pre_spike(pre_spike),
        .post_spike(post_spike),
        .reward(reward),
        .weight(weight),
        .current_out(current_out),
        .current_valid(current_valid),
        .eligibility(eligibility)
    );

    always #5 clk = ~clk;

    task restart;
        begin
            pre_spike = 0;
            post_spike = 0;
            reward = 0;
            @(negedge clk) rst_n = 0;
            @(negedge clk) rst_n = 1;
        end
    endtask

    task spikes(input pre, input post, input integer silence);
        begin
            pre_spike = pre;
            post_spike = post;
            @(negedge clk);
            pre_spike = 0;
            post_spike = 0;
            repeat (silence) @(negedge clk);
        end
    endtask

    task check(input condition, input [8*40-1:0] what);
        begin
            if (condition !== 1'b1)
                $fatal(1, "FAIL: %0s (weight %0d, eligibility %0d)", what, weight, eligibility);
            checks = checks + 1;
        end
    endtask

    initial begin
        restart;
        reward = 16'sh0100;
        repeat (20) @(negedge clk);
        check(weight === 16'sh0100, "a reward without spikes changes nothing");

        restart;
        spikes(1, 0, 0);
        check(current_valid && current_out === 16'sh0100, "a pre spike outputs the weight");

        restart;
        spikes(1, 0, 3);
        spikes(0, 1, 5);
        reward = 16'sh0100;
        repeat (10) @(negedge clk);
        check(weight > 16'sh0100, "a rewarded pair raises the weight");

        restart;
        spikes(1, 0, 3);
        spikes(0, 1, 0);
        reward = -16'sh7fff;
        repeat (50) @(negedge clk);
        check(weight === 0, "a punishment stops at zero");

        restart;
        spikes(0, 1, 2);
        spikes(1, 0, 400);
        check(eligibility === 0, "a depression is forgotten");

        $display("PASS: %0d checks", checks);
        $finish(0);
    end
endmodule
