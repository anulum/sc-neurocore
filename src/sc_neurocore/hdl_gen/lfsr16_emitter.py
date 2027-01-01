# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Standalone LFSR-16 RTL emitter with software-parity semantics

"""Standalone RTL emitter for the canonical 16-bit stochastic source.

The emitted module exposes the current generated 16-bit sample and a compare
output `bit_out = (state < threshold)`. Reset initialises `state` to the first
advanced LFSR sample, matching the software and Rust encoders which advance
before comparing.
"""

from __future__ import annotations

from ._ident import sanitize_ident


class Lfsr16Emitter:
    """Emit a synthesisable sixteen-bit Fibonacci LFSR.

    Parameters
    ----------
    module_name : str, default="sc_lfsr16_source"
        Verilog module identifier.
    seed : int, default=44257
        Initial state, masked to sixteen bits; zero becomes 0xACE1.
    tap_mask : int, default=46080
        Polynomial coefficients: bit ``degree - 1`` selects ``x**degree``; the constant term is one.
        The degree-sixteen bit is required. A coefficient at degree ``d`` selects state bit ``16 -
        d`` in the right-shifting Fibonacci recurrence. No maximal-period claim is made for
        arbitrary accepted masks.

    Raises
    ------
    ValueError
        If ``tap_mask`` is no integer of sixteen bits with the highest one set.
    """

    def __init__(
        self, module_name: str = "sc_lfsr16_source", seed: int = 0xACE1, tap_mask: int = 0xB400
    ) -> None:
        if (
            isinstance(tap_mask, bool)
            or not isinstance(tap_mask, int)
            or not 0x8000 <= tap_mask <= 0xFFFF
        ):
            raise ValueError(
                "tap_mask must be a sixteen-bit integer with the degree-sixteen bit set"
            )
        self.tap_mask = tap_mask
        self.module_name = sanitize_ident(module_name, context="module name")
        self.seed = seed & 0xFFFF
        if self.seed == 0:
            self.seed = 0xACE1

    def generate(self) -> str:
        """Return the standalone LFSR-16 Verilog module."""
        seed_hex = f"16'h{self.seed:04X}"
        first_sample_hex = f"16'h{self._advance(self.seed, self.tap_mask):04X}"
        feedback = " ^ ".join(
            f"state[{index}]" for index in range(16) if self.tap_mask & (1 << (15 - index))
        )
        lines = [
            f"module {self.module_name} (",
            "    input wire clk,",
            "    input wire rst_n,",
            "    input wire [15:0] threshold,",
            "    output wire bit_out,",
            "    output reg [15:0] state",
            ");",
            "",
            f"    localparam [15:0] SEED = {seed_hex};",
            f"    localparam [15:0] FIRST_SAMPLE = {first_sample_hex};",
            "    wire feedback;",
            "",
            "    // Compare the current generated sample before the next advance.",
            "    assign bit_out = (state < threshold);",
            f"    assign feedback = {feedback};",
            "",
            "    always @(posedge clk or negedge rst_n) begin",
            "        if (!rst_n) begin",
            "            state <= FIRST_SAMPLE;",
            "        end else begin",
            "            state <= {feedback, state[15:1]};",
            "        end",
            "    end",
            "endmodule",
        ]
        return "\n".join(lines)

    @staticmethod
    def _advance(state: int, tap_mask: int = 0xB400) -> int:
        feedback = (
            sum((state >> index) & 1 for index in range(16) if tap_mask & (1 << (15 - index))) & 1
        )
        return ((state >> 1) | (feedback << 15)) & 0xFFFF
