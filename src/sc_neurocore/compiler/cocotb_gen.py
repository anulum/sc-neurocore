# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Cocotb testbench generation

"""Cocotb testbench generation utilities for compiled neuron modules.

Generates Python-based verification testbenches for use with Cocotb and
open-source simulators like Icarus Verilog.
"""

from __future__ import annotations

from sc_neurocore.hdl_gen._ident import sanitize_ident

from .verilog_compiler_config import Q88


def generate_cocotb_testbench(
    module_name: str,
    *,
    data_width: int = 16,
    fraction: int = 8,
    n_steps: int = 200,
    input_current: float = 50.0,
) -> str:
    """Generate a Cocotb (Python) testbench for a compiled neuron.

    Parameters
    ----------
    module_name : str
        Verilog module name.
    data_width : int
        Fixed-point data width.
    fraction : int
        Fractional bits.
    n_steps : int
        Number of simulation clock cycles.
    input_current : float
        Input current value.

    Returns
    -------
    str
        Complete Cocotb Python testbench for a module with control ports.

    Raises
    ------
    ValueError
        If the word geometry is invalid, the current is nonfinite or outside
        the signed fixed-point range, or no hardware module can have the name.
    """
    module_name = sanitize_ident(module_name, "module name")
    q = Q88(data_width=data_width, fraction=fraction)
    q.require_in_range(input_current, "input_current")
    i_encoded = q.exact_code(input_current)
    lines = [
        f'"""Auto-generated Cocotb testbench for {module_name}.',
        "",
        "SC-NeuroCore deployment utilities.",
        f"Run: make SIM=icarus TOPLEVEL={module_name} MODULE=test_{module_name}",
        '"""',
        "",
        "from fractions import Fraction",
        "import cocotb",
        "from cocotb.clock import Clock",
        "from cocotb.triggers import RisingEdge, Timer",
        "",
        "",
        f"def encode_q(value: float, frac: int = {fraction}) -> int:",
        '    """Encode float to Q-format."""',
        f"    if not 0 <= frac <= {data_width}:",
        "        raise ValueError('invalid fraction')",
        "    scaled = Fraction(value) * (1 << frac)",
        f"    limit = 1 << {data_width - 1}",
        "    if not -limit <= scaled <= limit - 1:",
        "        raise ValueError('current outside signed input range')",
        "    return round(scaled)",
        "",
        "",
        "@cocotb.test()",
        f"async def test_{module_name}_spikes(dut):",
        f'    """Verify that {module_name} produces spikes with constant current."""',
        "",
        "    # Start clock (10 ns period = 100 MHz)",
        f"    assert len(dut.I_t) == {data_width}, 'I_t width differs from testbench'",
        "    clock = Clock(dut.clk, 10, 'ns')",
        "    cocotb.start_soon(clock.start())",
        "",
        "    # Reset",
        "    dut.rst.value = 1",
        "    dut.en.value = 0",
        "    dut.I_t.value = 0",
        "    await RisingEdge(dut.clk)",
        "    await RisingEdge(dut.clk)",
        "    dut.rst.value = 0",
        "    dut.en.value = 1",
        "    await RisingEdge(dut.clk)",
        "",
        "    # Apply constant current",
        f"    dut.I_t.value = {i_encoded}",
        "",
        f"    # Run {n_steps} cycles and count spikes",
        "    spike_count = 0",
        f"    for cycle in range({n_steps}):",
        "        await RisingEdge(dut.clk)",
        "        await Timer(1, 'ns')  # Combinational settling",
        "        if dut.spike_out.value == 1:",
        "            spike_count += 1",
        "",
        f"    dut._log.info(f'Spikes: {{spike_count}} in {n_steps} cycles')",
        "    assert spike_count > 0, 'No spikes detected — check current/threshold'",
        "",
        "",
        "@cocotb.test()",
        f"async def test_{module_name}_no_spike_zero_current(dut):",
        '    """Verify no spikes with zero current."""',
        "",
        f"    assert len(dut.I_t) == {data_width}, 'I_t width differs from testbench'",
        "    clock = Clock(dut.clk, 10, 'ns')",
        "    cocotb.start_soon(clock.start())",
        "",
        "    dut.rst.value = 1",
        "    dut.en.value = 0",
        "    dut.I_t.value = 0",
        "    await RisingEdge(dut.clk)",
        "    await RisingEdge(dut.clk)",
        "    dut.rst.value = 0",
        "    dut.en.value = 1",
        "    await RisingEdge(dut.clk)",
        "",
        "    # Zero current",
        "    dut.I_t.value = 0",
        "",
        "    spike_count = 0",
        "    for _ in range(100):",
        "        await RisingEdge(dut.clk)",
        "        await Timer(1, 'ns')",
        "        if dut.spike_out.value == 1:",
        "            spike_count += 1",
        "",
        "    dut._log.info(f'Zero-current spikes: {spike_count}')",
        "    assert spike_count == 0, f'Unexpected spikes with zero current: {spike_count}'",
        "",
        "",
        "@cocotb.test()",
        f"async def test_{module_name}_reset_clears_state(dut):",
        '    """Verify reset returns to initial state."""',
        "",
        f"    assert len(dut.I_t) == {data_width}, 'I_t width differs from testbench'",
        "    clock = Clock(dut.clk, 10, 'ns')",
        "    cocotb.start_soon(clock.start())",
        "",
        "    # Drive some current",
        "    dut.rst.value = 0",
        "    dut.en.value = 1",
        f"    dut.I_t.value = {i_encoded}",
        "    for _ in range(50):",
        "        await RisingEdge(dut.clk)",
        "",
        "    # Release reset at zero drive so a valid new spike cannot mask the reset.",
        "    dut.I_t.value = 0",
        "    dut.rst.value = 1",
        "    await RisingEdge(dut.clk)",
        "    await RisingEdge(dut.clk)",
        "    dut.rst.value = 0",
        "    await RisingEdge(dut.clk)",
        "",
        "    # After reset, no spike should fire immediately",
        "    await Timer(1, 'ns')",
        "    assert dut.spike_out.value == 0, 'Spike immediately after reset'",
        "",
    ]

    return "\n".join(lines)
