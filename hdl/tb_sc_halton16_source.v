// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Enabled samples of the base-two Halton source

`timescale 1ns / 1ps

module tb_sc_halton16_source;
    parameter DATA_WIDTH = 16;
    // A wider override must not overflow the repeat count or run for billions of clocks.
    localparam integer SAMPLES = 1 << (DATA_WIDTH < 16 ? DATA_WIDTH : 16);

    reg clk = 0;
    reg rst_n = 1;
    reg enable = 0;
    wire [DATA_WIDTH-1:0] quasi_random;
    wire valid;

    sc_halton16_source #(.DATA_WIDTH(DATA_WIDTH)) uut (
        .clk(clk),
        .rst_n(rst_n),
        .enable(enable),
        .quasi_random(quasi_random),
        .valid(valid)
    );

    always #5 clk = ~clk;

    // In a binary fraction the carry travels from the most significant
    // bit downwards. This predicts the sequence without reversing a counter.
    function [DATA_WIDTH-1:0] advance(input [DATA_WIDTH-1:0] word);
        integer pos;
        reg carry;
        begin
            carry = 1'b1;
            for (pos = DATA_WIDTH-1; pos >= 0; pos = pos - 1) begin
                advance[pos] = word[pos] ^ carry;
                carry = word[pos] & carry;
            end
        end
    endfunction

    integer issued = 0;
    integer paused = 0;
    reg [DATA_WIDTH-1:0] next_word, held_word;
    reg held_valid;

    task restart;
        begin
            rst_n = 0;
            next_word = 0;
            held_word = 0;
            held_valid = 0;
            #1;
            if (valid !== held_valid || quasi_random !== held_word)
                $fatal(1, "Output or valid did not clear on reset");
            @(negedge clk);
            if (valid !== held_valid || quasi_random !== held_word)
                $fatal(1, "Output or valid changed during reset");
            rst_n = 1;
        end
    endtask

    task step(input run);
        begin
            enable = run;
            #1;
            if (valid !== held_valid || quasi_random !== held_word)
                $fatal(1, "Output changed before the clock at sample %0d", issued);
            @(negedge clk);
            if (valid !== run)
                $fatal(1, "Valid at sample %0d: got %b, expected %b", issued, valid, run);
            held_valid = run;
            if (run) begin
                if (quasi_random !== next_word)
                    $fatal(1, "Sample %0d: got %h, expected %h", issued, quasi_random, next_word);
                held_word = next_word;
                next_word = advance(next_word);
                issued = issued + 1;
            end else begin
                if (quasi_random !== held_word)
                    $fatal(1, "Disabled source changed the word after %0d samples", issued);
                paused = paused + 1;
            end
        end
    endtask

    initial begin
        if ($test$plusargs("VCD") || $test$plusargs("vcd")) begin
            $dumpfile("tb_sc_halton16_source.vcd");
            $dumpvars(0, tb_sc_halton16_source);
        end
        @(negedge clk);
        restart;
        repeat (3) step(0);

        // The first enabled edge emits zero. Pause on the second sample
        // and resume at the third. At 16 bits this checks a full period and wrap.
        repeat (2) step(1);
        repeat (2) step(0);
        repeat (SAMPLES - 2) step(1);
        repeat (2) step(1);
        step(0);
        step(1);

        // Clear a non-zero output with valid high and restart at zero.
        restart;
        step(1);
        $display("PASS: %0d enabled, %0d disabled", issued, paused);
        $finish(0);
    end
endmodule
