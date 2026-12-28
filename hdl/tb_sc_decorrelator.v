// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Registered rotations of a shared stochastic word

`timescale 1ns / 1ps

module tb_sc_decorrelator;
    parameter NUM_STREAMS  = 4;
    parameter STREAM_WIDTH = 8;
    parameter SHIFT_SEED   = 32'hDEAD_BEEF;

    reg clk = 0;
    reg rst_n = 1;
    reg [STREAM_WIDTH-1:0] source_bits = 0;
    wire [NUM_STREAMS*STREAM_WIDTH-1:0] decorrelated;

    sc_decorrelator #(
        .NUM_STREAMS(NUM_STREAMS),
        .STREAM_WIDTH(STREAM_WIDTH),
        .SHIFT_SEED(SHIFT_SEED)
    ) uut (
        .clk(clk),
        .rst_n(rst_n),
        .source_bits(source_bits),
        .decorrelated(decorrelated)
    );

    always #5 clk = ~clk;

    integer phase;
    integer words = 0;
    reg [NUM_STREAMS*STREAM_WIDTH-1:0] expected;

    task restart;
        begin
            rst_n = 0;
            phase = 0;
            expected = 0;
            #1;
            if (decorrelated !== expected)
                $fatal(1, "Outputs did not clear on reset: %h", decorrelated);
            @(negedge clk);
            if (decorrelated !== expected)
                $fatal(1, "Outputs changed during reset: %h", decorrelated);
            rst_n = 1;
        end
    endtask

    // Drive at the falling edge. Check the previous register value before
    // the rising edge and the new word after the register has settled.
    task check_word(input [STREAM_WIDTH-1:0] word);
        integer stream, bit_index, seed, rotation;
        begin
            source_bits = word;
            #1;
            if (decorrelated !== expected)
                $fatal(1, "Output changed before the clock at word %0d", words);

            // Place each bit at its destination, independently of the RTL shifter.
            // This seed gives streams 0 and 1 the same offset at width eight.
            for (stream = 0; stream < NUM_STREAMS; stream = stream + 1) begin
                seed = (SHIFT_SEED >> (4 * (stream % 8))) & 15;
                rotation = ((stream & 15) ^ phase ^ seed) % STREAM_WIDTH;
                for (bit_index = 0; bit_index < STREAM_WIDTH; bit_index = bit_index + 1)
                    expected[stream*STREAM_WIDTH + (bit_index+rotation)%STREAM_WIDTH] =
                        word[bit_index];
            end
            @(negedge clk);
            if (decorrelated !== expected)
                $fatal(1, "Rotation at word %0d, phase %0d, input %h: got %h, expected %h",
                       words, phase, word, decorrelated, expected);
            phase = (phase + 1) % 16;
            words = words + 1;
        end
    endtask

    integer value;
    initial begin
        if ($test$plusargs("VCD") || $test$plusargs("vcd")) begin
            $dumpfile("tb_sc_decorrelator.vcd");
            $dumpvars(0, tb_sc_decorrelator);
        end
        @(negedge clk);
        restart;
        // Visit every byte at every phase. A full period can return the same word.
        for (value = 0; value < 256; value = value + 1)
            repeat (16) check_word(value[STREAM_WIDTH-1:0]);

        // Reset with a non-zero output and an advanced phase.
        check_word({STREAM_WIDTH{1'b1}});
        restart;
        check_word(1);
        $display("PASS: %0d words, %0d streams", words, NUM_STREAMS);
        $finish(0);
    end
endmodule
