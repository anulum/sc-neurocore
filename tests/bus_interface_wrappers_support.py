# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Support for former test_bus_interface_wrappers.py

"""Shared bus generation inputs and a mixed-width adapter for the maintained LIF core."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from sc_neurocore.hdl_gen.bus_interface import (
    BusProtocol,
    generate_bus_wrapper,
    generate_register_map,
)

LIF_PARAMS = {"P_V_REST": 16, "P_V_THRESH": 16, "P_TAU_M": 16}

LIF_RTL = str(Path(__file__).resolve().parents[1] / "hdl" / "sc_lif_neuron.v")

# Drive a real neuron with zero-extended current and gain. One refractory
# cycle between spikes lets each bus test distinguish a pulse from a level.
MIXED_NEURON_SV = """\
`timescale 1ns/1ps
module sc_lif_mixed (
    input  wire        clk,
    input  wire        rst,
    input  wire        en,
    input  wire [15:0] I_t,
    input  wire [7:0]  P_GAIN,
    input  wire        P_FLAG,
    input  wire [31:0] P_WIDE,
    output wire        spike_out
);
    wire signed [31:0] unused_voltage;
    sc_lif_neuron #(.DATA_WIDTH(32), .FRACTION(4), .REFRACTORY_PERIOD(1)) lif (
        .clk(clk), .rst_n(~rst & en & P_FLAG), .leak_k(P_WIDE),
        .gain_k({24'b0, P_GAIN}), .I_t({16'b0, I_t}), .noise_in(32'b0),
        .spike_out(spike_out), .v_out(unused_voltage)
    );
endmodule
"""

# A sustained current of 0x120 with gain 0x5a exceeds threshold after
# one active edge. One refractory edge then holds the output low.
MIXED_MONITOR_SV = """\
    integer irq_pulses = 0;
    reg expected_irq = 1'b0;
    always @(posedge clk) begin
        if (dut.u_neuron.en === 1'b1) begin
            if (dut.u_neuron.I_t !== 16'h0120 || dut.u_neuron.P_GAIN !== 8'h5A ||
                dut.u_neuron.P_FLAG !== 1'b1 || dut.u_neuron.P_WIDE !== 32'hCAFE_BEBE)
                $fatal(1, "wrong value at a neuron input");
            if (irq_spike !== expected_irq)
                $fatal(1, "expected irq %b, saw %b", expected_irq, irq_spike);
            expected_irq <= ~expected_irq;
            if (irq_spike) irq_pulses <= irq_pulses + 1;
        end else begin
            expected_irq <= 1'b0;
            if (dut.u_neuron.en === 1'b0 && irq_spike !== 1'b0)
                $fatal(1, "spike while disabled");
        end
    end
"""

__all__ = [
    "MIXED_MONITOR_SV",
    "LIF_RTL",
    "MIXED_NEURON_SV",
    "cast",
    "pytest",
    "BusProtocol",
    "generate_bus_wrapper",
    "generate_register_map",
    "LIF_PARAMS",
]
