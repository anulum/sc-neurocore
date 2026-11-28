# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Standalone Sobol-16 RTL emitter with software-parity semantics

"""Standalone RTL emitter for the 16-bit Sobol stochastic source.

Reset initialises the output to the first advanced Sobol sample, matching the
software and Rust encoders which advance before comparing to the threshold.
"""

from __future__ import annotations

from ..edge.sobol import sobol_direction_numbers
from ._ident import sanitize_ident


class Sobol16Emitter:
    """Emit a synthesisable Sobol coordinate with the software advance convention.

    Parameters
    ----------
    module_name : str, default "sc_sobol16_source"
        Verilog module identifier.
    seed : int, default 0
        Digital shift, masked to sixteen bits.
    dimension : int, default 1
        Joe-Kuo coordinate from 1 to 16, inclusive; booleans are refused.
    """

    def __init__(
        self, module_name: str = "sc_sobol16_source", seed: int = 0, dimension: int = 1
    ) -> None:
        self._directions = sobol_direction_numbers(dimension)
        self.module_name = sanitize_ident(module_name, context="module name")
        self.seed = seed & 0xFFFF

    def generate(self) -> str:
        """Return the standalone Sobol-16 Verilog module."""
        seed_hex = f"16'h{self.seed:04X}"
        first_sample_hex = f"16'h{(self.seed ^ 0x8000) & 0xFFFF:04X}"
        lines = [
            f"module {self.module_name} (",
            "    input wire clk,",
            "    input wire rst_n,",
            "    input wire [15:0] threshold,",
            "    output wire bit_out,",
            "    output reg [15:0] value,",
            "    output reg [15:0] index",
            ");",
            "",
            f"    localparam [15:0] SEED = {seed_hex};",
            f"    localparam [15:0] FIRST_SAMPLE = {first_sample_hex};",
            "",
            "    reg [15:0] direction;",
            "    reg [31:0] sample_index;",
            "",
            "    // Compare the current generated sample before the next advance.",
            "    assign bit_out = (value < threshold);",
            "",
            "    always @(*) begin",
            "        casez (sample_index)",
            *[
                f"            32'b{'?' * (31 - index)}1{'0' * index}: direction = 16'h{word:04X};"
                for index, word in enumerate(self._directions)
            ],
            "            default: direction = (sample_index == 0) ? 16'h8000 : 16'h0000;",
            "        endcase",
            "    end",
            "",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            "            value <= FIRST_SAMPLE;",
            "            index <= 16'd1;",
            "            sample_index <= 32'd1;",
            "        end else begin",
            "            value <= value ^ direction;",
            "            index <= index + 16'd1;",
            "            sample_index <= sample_index + 32'd1;",
            "        end",
            "    end",
            "endmodule",
        ]
        return "\n".join(lines)
