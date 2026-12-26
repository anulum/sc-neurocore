# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — runs of compiled networks under a changing input

"""Compile a NIR graph and run its circuit in Icarus Verilog, one input per step."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.nir_bridge import compile_network_to_fpga, from_nir, from_scnetwork

_WIDTH = 24
_FRACTION = 12


def _words(values: np.ndarray[Any, Any]) -> str:
    """Return one Verilog literal that holds the values in their lanes, the first one lowest."""
    q = Q88(data_width=_WIDTH, fraction=_FRACTION)
    mask = (1 << _WIDTH) - 1
    packed = sum((q.encode(float(value)) & mask) << (_WIDTH * i) for i, value in enumerate(values))
    return f"{_WIDTH * len(values)}'h{packed:x}"


def circuit_spikes(
    graph: Any,
    drive: np.ndarray[Any, Any],
    folder: Path,
    interconnect: Literal["direct", "folded"] | None = None,
    idle_clocks: int = 0,
) -> dict[str, list[list[int]]]:
    """Return the spikes of every population in every step of the compiled graph.

    The circuit runs on without an input for the steps that its timing says it is behind,
    and the output before the first step has to be silent.

    Parameters
    ----------
    graph : nir.NIRGraph
        Graph with one input.
    drive : numpy.ndarray
        Input of every step, one row per step.
    folder : pathlib.Path
        New folder for the sources and the simulation.
    interconnect : str or None
        Circuit between the populations; ``None`` leaves the choice to the compiler.
    idle_clocks : int
        Clocks without ``en`` after every clock with it. The spikes of a step are read
        after them.

    Returns
    -------
    dict[str, list[list[int]]]
        One list of zeros and ones per step for every population.
    """
    lowered = from_scnetwork(from_nir(graph))
    result = compile_network_to_fpga(
        lowered,
        module_name="dut",
        interconnect=interconnect,
        data_width=_WIDTH,
        fraction=_FRACTION,
    )
    folded = interconnect == "folded"
    late = result.timing.latency_steps
    drive = np.concatenate([drive, np.zeros((late, drive.shape[1]))])
    feed = "\n".join(f"        drive[{step}] = {_words(row)};" for step, row in enumerate(drive))
    bench = f"""`timescale 1ns / 1ps
module bench;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    integer step = 0;
    integer phase = 0;
    reg [{_WIDTH * drive.shape[1] - 1}:0] drive [0:{len(drive)}];
    wire [{result.total_neurons - 1}:0] spikes;
    wire done;
    always #5 clk = ~clk;
    always @(posedge clk) if (rst_n) phase <= phase == {idle_clocks} ? 0 : phase + 1;
    dut dut (.clk(clk), .rst_n(rst_n), .en(rst_n && phase == 0), .I_ext_flat(drive[step]),
        .spike_bus(spikes){", .tick_done(done)" if folded else ""});
    {"" if folded else "assign done = rst_n;"}
    initial begin
{feed}
        drive[{len(drive)}] = 0;
        #23 rst_n = 1'b1;
        while (step < {len(drive)}) begin
            @(posedge clk) #1;
            if (done && phase == 0) begin
                $display("%b", spikes);
                step = step + 1;
            end
        end
        $finish(0);
    end
endmodule
"""
    folder.mkdir()
    texts = {**result.neuron_modules, "top": result.top_module, "bench": bench}
    for name, text in texts.items():
        (folder / f"{name}.v").write_text(text, encoding="utf-8")
    build = ["iverilog", "-g2012", "-o", "bench.vvp", *(f"{name}.v" for name in texts)]
    subprocess.run(build, cwd=folder, check=True)
    ran = subprocess.run(
        ["vvp", "-n", "bench.vvp"], cwd=folder, check=True, capture_output=True, text=True
    )
    rows = [[int(bit) for bit in reversed(line)] for line in ran.stdout.split()]
    assert len(rows) == len(drive) and not np.any(rows[:late])
    rows = rows[late:]
    spikes: dict[str, list[list[int]]] = {}
    start = 0
    for population in lowered.populations:
        end = start + population.n_neurons
        spikes[population.name] = [row[start:end] for row in rows]
        start = end
    return spikes
