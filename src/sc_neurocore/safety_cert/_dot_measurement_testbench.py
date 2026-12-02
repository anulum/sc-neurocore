# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — End-to-end measurement transaction checks

"""Generate a clocked tester for serialised inputs, timing and native score words."""

from __future__ import annotations

from collections.abc import Sequence


def _pack(words: Sequence[int], width: int) -> int:
    """Put lane zero in the least-significant word of the transfer frame."""
    return sum(word << (index * width) for index, word in enumerate(words))


def measurement_testbench(
    cases: Sequence[Sequence[int]],
    scores: Sequence[Sequence[int]],
    input_width: int,
    output_width: int,
    busy_cycles: int,
) -> str:
    """Test reset, short-frame start, control isolation, edge count and score readout."""
    input_bits, output_bits = len(cases[0]) * input_width, len(scores[0]) * output_width
    checks = "\n".join(
        f"        transact({input_bits}'h{_pack(row, input_width):x}, "
        f"{output_bits}'h{_pack(score, output_width):x});"
        for row, score in zip(cases, scores, strict=True)
    )
    return f"""
`timescale 1ns / 1ps
module measurement_tb;
    reg clk = 0, rst_n = 0, load = 0, serial_in = 0, start = 0, read = 0;
    wire serial_out, busy, done;
    sc_dot_measurement dut(.*);
    task tick;
        begin
            #5 clk = 1;
            #1;
            #4 clk = 0;
        end
    endtask

    task transact(input [{input_bits - 1}:0] operands, input [{output_bits - 1}:0] expected);
        integer i;
        reg [{output_bits - 1}:0] observed;
        begin
            load = 1;
            for (i = {input_bits - 1}; i >= 0; i = i - 1) begin
                serial_in = operands[i];
                tick;
                if (busy !== 0 || done !== 0) $fatal(1, "trigger asserted during frame load");
            end
            serial_in = ~operands[0];
            tick; // Full input frame ignores this extra load.
            load = 0;
            start = 1;
            tick;
            if (busy !== 1 || done !== 0) $fatal(1, "start did not open the trigger");
            for (i = 1; i <= {busy_cycles}; i = i + 1) begin
                start = (i == 1);
                load = (i == 1);
                read = (i == 1);
                tick;
                if (busy !== (i < {busy_cycles}) || done !== (i == {busy_cycles}))
                    $fatal(1, "trigger or completion edge differs from the contract");
            end
            observed = 0;
            read = 1;
            for (i = 0; i < {output_bits}; i = i + 1) begin
                observed = {{observed[{output_bits - 2}:0], serial_out}};
                tick;
                if (busy !== 0 || done !== 0) $fatal(1, "trigger asserted during result read");
            end
            read = 0;
            if (observed !== expected) $fatal(1, "serial score %h differs from %h", observed, expected);
        end
    endtask

    initial begin
        tick;
        rst_n = 1;
        load = 1;
        tick;
        load = 0;
        start = 1;
        tick;
        if (busy !== 0 || done !== 0) $fatal(1, "an incomplete frame started a transaction");
        start = 0;
        rst_n = 0;
        tick;
        rst_n = 1;
{checks}
        $display("SCN_MEASUREMENT_COMPLETE {len(cases)}");
        $finish;
    end
endmodule
"""
