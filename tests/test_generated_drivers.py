# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — generated drivers on a simulated neuron
"""Every generated driver starts, resets and reads a neuron that Icarus simulates."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from sc_neurocore.compiler.deployment import generate_host_driver, generate_riscv_driver
from sc_neurocore.hdl_gen.bus_interface import BusProtocol
from sc_neurocore.neurons.equation_builder import EquationNeuron, from_equations
from tests.bus_rtl_support import WrappedNeuron
from tests.neuron_rtl_support import needs_icarus

needs_cc = pytest.mark.skipif(shutil.which("cc") is None, reason="a C compiler builds the driver")
WIDTH, FRACTION = 18, 9
Step = tuple[str] | tuple[str, float]
NAMES = ("rest", "tau", "gain")

_BUS_BY_PIPE = """
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static uint32_t transfer(char command, uint32_t address, uint32_t word) {
    unsigned answer;
    printf("%c %x %x\\n", command, (unsigned)address, (unsigned)word);
    fflush(stdout);
    if (scanf("%x", &answer) != 1) exit(2);
    return answer;
}
void mmio_write(uint32_t address, uint32_t word) { transfer('w', address, word); }
uint32_t mmio_read(uint32_t address) { return transfer('r', address, 0); }
#define MMIO_WR(address, word) mmio_write((address), (word))
#define MMIO_RD(address) mmio_read(address)
"""


def _leaky(rest: float, tau: float, gain: float) -> EquationNeuron:
    """Return a leaky neuron that starts at zero."""
    return from_equations(
        "dv/dt = -(v - rest)/tau + gain*I",
        threshold="v > 1",
        reset="v = rest",
        params={"rest": rest, "tau": tau, "gain": gain},
        init={"v": 0.0},
        dt=0.25,
    )


def _python(directory: Path, cell: WrappedNeuron, steps: list[Step]) -> list[int]:
    """Call the methods of the Python driver and return the counts they read."""
    source = generate_host_driver(
        "cell",
        cell.ports.parameter_widths,
        base_address=0,
        data_width=WIDTH,
        fraction=FRACTION,
    )
    names: dict[str, Any] = {}
    exec(compile(source, str(directory / "cell_driver.py"), "exec"), names)
    driver = names["CellDriver"](read_fn=cell.read, write_fn=cell.write)
    counts = []
    for name, *values in steps:
        if name == "wait":
            cell.wait(int(values[0]))
        elif name == "get_spikes":
            counts.append(driver.get_spike_count())
        else:
            getattr(driver, name)(*values)
    return counts


def _program(directory: Path, cell: WrappedNeuron, header: str, steps: list[Step]) -> list[int]:
    """Build a C program that takes the steps, and carry its transfers to the neuron."""
    lines = []
    for name, *values in steps:
        if name == "wait":
            lines.append(f"transfer('t', 0, {int(values[0])});")
        elif name == "get_spikes":
            lines.append('printf("= %u\\n", (unsigned)cell_get_spikes());')
        else:
            lines.append(f"cell_{name}({', '.join(map(repr, values))});")
    source = directory / "program.c"
    source.write_text(
        f"{_BUS_BY_PIPE}\n{header}\nint main(void) {{\n{chr(10).join(lines)}\nreturn 0;\n}}\n",
        encoding="utf-8",
    )
    program = directory / "program"
    subprocess.run(
        ["cc", "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-o", str(program), str(source)],
        check=True,
        timeout=60,
    )
    counts = []
    with subprocess.Popen(
        [str(program)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as running:
        assert running.stdin is not None
        assert running.stdout is not None
        for line in running.stdout:
            command, *numbers = line.split()
            if command == "=":
                counts.append(int(numbers[0]))
                continue
            address, word = (int(number, 16) for number in numbers)
            running.stdin.write(f"{cell.transfer(command, address, word):x}\n")
            running.stdin.flush()
    assert running.returncode == 0
    return counts


def _c(directory: Path, cell: WrappedNeuron, steps: list[Step]) -> list[int]:
    """Take the steps in C with the header of the host driver."""
    header = generate_host_driver(
        "cell",
        cell.ports.parameter_widths,
        language="c",
        base_address=0,
        data_width=WIDTH,
        fraction=FRACTION,
    )
    return _program(directory, cell, header, steps)


def _riscv(directory: Path, cell: WrappedNeuron, steps: list[Step]) -> list[int]:
    """Take the steps in C with the header for a RISC-V core and a bus of its own."""
    header = generate_riscv_driver(
        "cell",
        dict.fromkeys(NAMES, WIDTH),
        base_address=0,
        data_width=WIDTH,
        fraction=FRACTION,
    )
    return _program(directory, cell, header, steps)


Driver = Callable[[Path, WrappedNeuron, list[Step]], list[int]]
_DRIVERS = [pytest.param(_python), pytest.param(_c, marks=needs_cc)]
_DRIVERS.append(pytest.param(_riscv, marks=needs_cc))
_PARAMETERS: list[Step] = [("set_rest", 0.25), ("set_tau", 4.0), ("set_gain", 2.0)]


@needs_icarus
@pytest.mark.parametrize("bus", ["axi_lite", "wishbone"])
@pytest.mark.parametrize("take", _DRIVERS)
def test_the_start_of_the_guide_runs_the_model_with_its_parameters(
    tmp_path: Path, take: Driver, bus: BusProtocol
) -> None:
    """After reset, parameters and enable the neuron fires as the standalone module does."""
    model = _leaky(0.25, 4.0, 2.0)
    steps = [("reset",), *_PARAMETERS, ("enable",), ("set_current", 1.5), ("wait", 200)]
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION, bus) as cell:
        counts = take(tmp_path, cell, [*steps, ("get_spikes",)])
        seen = cell.wait(0)
    assert seen.steps > 200
    assert counts[0] > 20
    assert (seen.spikes - counts[0] <= 2, seen.differences) == (True, 0)


@needs_icarus
@pytest.mark.parametrize("take", _DRIVERS)
def test_a_reset_leaves_the_neuron_at_its_start_until_it_is_enabled(
    tmp_path: Path, take: Driver
) -> None:
    """A running neuron returns to its first state, counts from zero and waits."""
    model = _leaky(0.25, 4.0, 2.0)
    running = [*_PARAMETERS, ("set_current", 1.5), ("enable",), ("wait", 50), ("get_spikes",)]
    with WrappedNeuron(tmp_path, model, model, NAMES, WIDTH, FRACTION) as cell:
        counts = take(tmp_path, cell, [*running, ("reset",), ("wait", 50), ("get_spikes",)])
        stopped = cell.wait(0)
        assert cell.wait(20) == stopped
        # Neither held in reset nor enabled: the control register is clear.
        assert cell.read(0) == 0
    assert counts[0] > 5
    assert (counts[1], stopped.state, stopped.differences) == (0, 0, 0)
