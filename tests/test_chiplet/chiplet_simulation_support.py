# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — simulation of a generated chiplet package

"""Run a generated package in Icarus Verilog and count what passes each bridge and each die."""

from __future__ import annotations

import subprocess
from pathlib import Path

from sc_neurocore.chiplet import ChipletGenerator, ChipletTopology, RoutingTable
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[2]
_PRIMITIVES = ("sc_aer_router.v", "sc_aer_priority_queue.v", "sc_cdc_primitives.v")


def _bench(topology: ChipletTopology, source: int, neurons: list[int]) -> str:
    """Return a test bench that sends one event of each neuron of die ``source``."""
    dies = [die.die_id for die in topology.dies]
    clocks = "\n".join(
        f"    reg c{die.die_id} = 0; always #{die.clock_period_ns / 2:.4f} "
        f"c{die.die_id} = ~c{die.die_id};\n"
        f"    wire r{die.die_id}, v{die.die_id}; integer got{die.die_id} = 0;\n"
        f"    always @(posedge c{die.die_id}) if (v{die.die_id}) "
        f"got{die.die_id} <= got{die.die_id} + 1;"
        for die in topology.dies
    )
    ports = ",\n        ".join(
        f".clk_die_{d}(c{d}), .die_{d}_spike_valid({'valid' if d == source else chr(49) + chr(39) + 'b0'}),"
        f" .die_{d}_spike_ready(r{d}), .die_{d}_spike_id(neuron),"
        f" .die_{d}_out_valid(v{d}), .die_{d}_out_ready(1'b1), .die_{d}_out_id(), .die_{d}_out_weight()"
        for d in dies
    )
    edges = [(link.src_die, link.dst_die) for link in topology.links]
    counters = "\n".join(
        f"    integer sent_{a}_{b} = 0; always @(posedge c{a}) if (rst_n && "
        f"dut.bridge_{a}_{b}_inst.s_tvalid && dut.bridge_{a}_{b}_inst.s_tready) "
        f"sent_{a}_{b} <= sent_{a}_{b} + 1;"
        for a, b in edges
    )
    report = "\n".join(
        [f'        $display("die {d} %0d", got{d});' for d in dies]
        + [f'        $display("link {a} {b} %0d", sent_{a}_{b});' for a, b in edges]
        + [
            f'        $display("crossing {a} {b} %0d %0d", '
            f"dut.bridge_{a}_{b}_inst.cdc_fifo.DEPTH_LOG2, "
            f"$size(dut.bridge_{a}_{b}_inst.cdc_fifo.wr_ptr_gray_rd));"
            for a, b in edges
        ]
    )
    choice = "\n".join(f"            {i}: chosen = {n};" for i, n in enumerate(neurons))
    return f"""`timescale 1ns/1ps
module bench;
    reg rst_n = 0, go = 0, valid = 0; reg [9:0] neuron = 0; integer sent = 0;
{clocks}
    function [9:0] chosen(input integer index);
        case (index)
{choice}
            default: chosen = 0;
        endcase
    endfunction
    sc_chiplet_top dut (.rst_n(rst_n),
        {ports}
    );
{counters}
    always @(posedge c{source}) if (go) begin
        if (!valid && sent == 0) begin valid <= 1; neuron <= chosen(0); end
        else if (valid && r{source}) begin
            sent <= sent + 1; valid <= sent + 1 < {len(neurons)}; neuron <= chosen(sent + 1);
        end
    end
    initial begin
        #100 rst_n = 1;
        #100 go = 1;
        #3000;
{report}
        $finish;
    end
endmodule
"""


def run_package(
    folder: Path, topology: ChipletTopology, table: RoutingTable
) -> tuple[dict[int, int], dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int]]]:
    """Generate the package, send one event of each routed neuron, and return the counts.

    Parameters
    ----------
    folder : Path
        Folder for the generated sources and the simulation.
    topology : ChipletTopology
        Package to generate.
    table : RoutingTable
        Routes of the only die that sends events.

    Returns
    -------
    tuple[dict[int, int], dict[tuple[int, int], int], dict[tuple[int, int], tuple[int, int]]]
        Events delivered on each die, events accepted by each bridge, and the depth exponent
        and synchroniser stages of the FIFO in each elaborated bridge.
    """
    sources = [_ROOT / "hdl" / name for name in _PRIMITIVES]
    package = ChipletGenerator().generate(topology, {table.die_id: table}).to_dict()
    neurons = sorted({entry.src_neuron for entry in table.entries})
    package["bench.sv"] = _bench(topology, table.die_id, neurons)
    for name, text in package.items():
        if name.endswith(".sv"):
            sources.append(folder / name)
            sources[-1].write_text(text, encoding="utf-8")
    image = folder / "package.vvp"
    subprocess.run(
        ["iverilog", "-g2012", "-s", "bench", "-o", str(image), *map(str, sources)],
        check=True,
        timeout=time_limit(60),
    )
    output = subprocess.run(
        ["vvp", str(image)], check=True, capture_output=True, text=True, timeout=time_limit(60)
    ).stdout
    delivered: dict[int, int] = {}
    passed: dict[tuple[int, int], int] = {}
    crossings: dict[tuple[int, int], tuple[int, int]] = {}
    for line in output.splitlines():
        kind, *words = line.split()
        if kind == "die":
            delivered[int(words[0])] = int(words[1])
        elif kind == "link":
            passed[int(words[0]), int(words[1])] = int(words[2])
        elif kind == "crossing":
            crossings[int(words[0]), int(words[1])] = (int(words[2]), int(words[3]))
    return delivered, passed, crossings
