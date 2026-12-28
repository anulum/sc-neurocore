# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The state of a folded network lies in a memory

"""A folded network keeps its state in memories that a synthesis can build from block RAM.

A block RAM has no reset and answers a cycle after it was asked. The circuit has to compute the
same spikes with it: after a reset in the middle of a run, with a clock enable that pauses, and for
a population of a single neuron, whose word is read and written in the same cycle.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.nir_bridge import compile_network_to_fpga
from sc_neurocore.nir_bridge.neuron_graph import ConnectionSpec, NeuronGraph, NeuronSpec
from tools.host_limits import time_limit

TICKS = 12
CURRENTS = [1.5, 2.25, 3.0]


def _network(first: int, second: int) -> NeuronGraph:
    """Return three inputs in front of two populations, the second one with a loop."""
    rng = np.random.default_rng(first)
    populations = [
        NeuronSpec(name=name, neuron_type="lif", n_neurons=size, params={}, dt=1.0)
        for name, size in (("inp", first), ("out", second))
    ]
    connections = [
        ConnectionSpec(src="stim", dst="inp", weights=rng.uniform(0.2, 1, (first, 3))),
        ConnectionSpec(src="inp", dst="out", weights=rng.uniform(0.5, 1.5, (second, first))),
        ConnectionSpec(src="out", dst="out", weights=rng.uniform(-1, 0.5, (second, second))),
    ]
    return NeuronGraph(populations, connections, input_pop="stim", output_pop="out", dt=1.0)


def _write(folder: Path, first: int, second: int, interconnect: str) -> list[Path]:
    """Compile a network and return the files of its circuit."""
    circuit = compile_network_to_fpga(_network(first, second), interconnect=interconnect)
    assert circuit.interconnect == interconnect
    sources = {"top": circuit.top_module, **circuit.neuron_modules}
    folder.mkdir()
    files = [folder / f"{name}.v" for name in sources]
    for file, text in zip(files, sources.values(), strict=True):
        file.write_text(text, encoding="utf-8")
    return files


def _spikes(folder: Path, files: list[Path], neurons: int, *, folded: bool) -> list[list[str]]:
    """Run a circuit twice with a reset in between and return the spikes of each step."""
    packed = sum(round(value * 256) << (16 * k) for k, value in enumerate(CURRENTS))
    done = "wire tick_done;" if folded else "wire tick_done = 1'b1;"
    port = ", .tick_done(tick_done)" if folded else ""
    # The folded circuit pauses in a pattern of cycles; the other one shows a step in every cycle.
    enable = "cycle % 5 != 2" if folded else "1"
    bench = folder / "bench.v"
    bench.write_text(
        f"""`timescale 1ns / 1ps
module bench;
  reg clk = 0, rst_n = 0, en = 1; integer cycle = 0, steps = 0, run;
  wire [{neurons - 1}:0] spike_bus; {done}
  sc_nir_network uut (.clk(clk), .rst_n(rst_n), .en(en), .I_ext_flat(48'h{packed:x}),
                      .spike_bus(spike_bus){port});
  always #5 clk = ~clk;
  initial begin
    for (run = 0; run < 2; run = run + 1) begin
      rst_n = 0; #23; rst_n = 1; steps = 0;
      while (steps < {TICKS}) begin
        @(posedge clk); #1;
        if (tick_done && en) begin $display("R%0d %b", run, spike_bus); steps = steps + 1; end
        cycle = cycle + 1; en = {enable};
      end
      en = 1; #2;
    end
    $finish;
  end
endmodule
""",
        encoding="utf-8",
    )
    program = folder / "bench.vvp"
    commands: list[list[str | Path]] = [
        ["iverilog", "-g2012", "-o", program, bench, *files],
        ["vvp", program],
    ]
    for command in commands:
        ran = subprocess.run(command, capture_output=True, text=True, timeout=time_limit(120))
        assert ran.returncode == 0, ran.stderr
    return [re.findall(rf"^R{run} ([01]+)$", ran.stdout, re.MULTILINE) for run in range(2)]


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
@pytest.mark.parametrize(("first", "second"), [(1, 1), (1, 5), (6, 1), (4, 7)])
def test_a_folded_network_starts_again_after_a_reset(
    tmp_path: Path, first: int, second: int
) -> None:
    """Both runs give the spikes of the circuit with one module for each neuron.

    They do so too when a word that is read in the cycle of its own write is unknown, as the
    memory tells Yosys that it may be.
    """
    files = _write(tmp_path / "direct", first, second, "direct")
    direct = _spikes(tmp_path / "direct", files, first + second, folded=False)
    expected = direct[0]
    assert len(expected) == TICKS
    assert any("1" in row for row in expected)
    assert direct == [expected, expected]

    files = _write(tmp_path / "folded", first, second, "folded")
    assert _spikes(tmp_path / "folded", files, first + second, folded=True) == direct
    text = files[0].read_text(encoding="utf-8")
    assert text.count("(* no_rw_check *)") == 2
    text, changed = re.subn(
        r"(state_read_(\d) <= )(state_bram_\d\[nidx_next\]);",
        r"\1(!phase && pidx == \2 && nidx == nidx_next) ? 16'bx : \3;",
        text,
    )
    assert changed == 2
    files[0].write_text(text, encoding="utf-8")
    assert _spikes(tmp_path / "folded", files, first + second, folded=True) == direct


@pytest.mark.skipif(shutil.which("yosys") is None, reason="needs Yosys")
def test_a_synthesis_finds_one_clocked_memory_for_each_population(tmp_path: Path) -> None:
    """Without a reset and with a clocked read it stays a memory; it was a list of registers."""
    files = _write(tmp_path / "folded", 65, 8, "folded")
    read = " ".join(f'"{file}"' for file in files if "_pe" in file.name or file.stem == "top")
    script = (
        f"read_verilog {read}; hierarchy -top sc_nir_network; proc; opt; memory -nomap; "
        "cd sc_nir_network; select -assert-count 2 t:$mem_v2 state_bram_* %i; "
        "select -assert-count 2 t:$mem_v2 state_bram_* %i r:RD_CLK_ENABLE=1'1 %i"
    )
    ran = subprocess.run(
        ["yosys", "-q", "-p", script], capture_output=True, text=True, timeout=time_limit(120)
    )
    assert ran.returncode == 0, ran.stdout + ran.stderr
    assert "list of registers" not in ran.stdout + ran.stderr


def test_only_a_large_population_asks_for_block_ram(tmp_path: Path) -> None:
    """From 65 neurons the state asks for it, as the advice on storage says."""
    text = _write(tmp_path / "folded", 65, 64, "folded")[0].read_text(encoding="utf-8")
    hint = '(* ram_style = "block" *)'
    assert text.count(hint) == 1
    assert re.search(re.escape(hint) + r"\s+reg \[15:0\] state_bram_0 \[0:64\];", text)
