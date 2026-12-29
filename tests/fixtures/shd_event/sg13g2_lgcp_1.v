// SPDX-License-Identifier: AGPL-3.0-or-later
// Commercial license available
// © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
// © Code 2020–2026 Miroslav Šotek. All rights reserved.
// ORCID: 0009-0009-3560-0851
// Contact: www.anulum.li | protoscience@anulum.li
// SC-NeuroCore — Clock gate for SHD event simulation and lint

`timescale 1ns / 1ps

// The latch follows GATE while CLK is low. During the high phase, GCLK
// passes CLK only when the latch holds a one. The first low phase sets
// its initial value. This simulation uses no reset or cell delays.
module sg13g2_lgcp_1(input wire CLK, GATE, output wire GCLK);
    reg held;
    // While the latch is transparent, CLK holds GCLK low.
    always_latch if (!CLK) held = GATE;
    assign GCLK = CLK && held;
endmodule
