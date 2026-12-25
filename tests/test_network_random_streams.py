# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — every neuron of a compiled network draws its own random numbers

"""Compare the random streams of a network's neurons in its three circuits."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.nir_bridge import (
    ConnectionSpec,
    NetworkCompilationResult,
    NeuronGraph,
    NeuronSpec,
    compile_network_to_fpga,
    quantise_graph,
)
from sc_neurocore.nir_bridge.fpga_aer_interconnect import build_aer_interconnect
from sc_neurocore.nir_bridge.fpga_direct_interconnect import build_direct_interconnect

_NOISY = {
    "equations": ["dv/dt = -v / tau + I + sigma * randn()"],
    "threshold": "v > 1.0",
    "reset": "v = 0.0",
    "default_params": {"tau": 4.0, "sigma": 1.5},
    "rng_seed": 2026,
}
_LAST_STREAM = 2**32 - 1
_Q = Q88(data_width=16, fraction=8)


def _network(sizes: list[int], *, stream: int = 100, **params: Any) -> NeuronGraph:
    """Return noisy populations of the given sizes, each fed by the same two inputs."""
    populations = [
        NeuronSpec(
            f"noisy{index}",
            "noisy_lif",
            size,
            params=params,
            dt=0.25,
            template={**_NOISY, "random_stream": stream},
        )
        for index, size in enumerate(sizes)
    ]
    return NeuronGraph(
        populations=populations,
        connections=[
            ConnectionSpec("stim", population.name, np.full((population.n_neurons, 2), 0.5))
            for population in populations
        ],
        input_pop="stim",
        output_pop=populations[-1].name,
        dt=0.25,
    )


def _streams(result: NetworkCompilationResult) -> list[int]:
    """Return the stream numbers the top module hands to its neurons, in their order."""
    return [int(word) for word in re.findall(r"\.P_RNG_STREAM\(32'd(\d+)\)", result.top_module)]


def _raster(result: NetworkCompilationResult, folder: Path, steps: int) -> list[str]:
    """Return the spike bus of the compiled network after every step."""
    current = _Q.encode(1.0)
    bench = f"""`timescale 1ns / 1ps
module bench;
    reg clk = 1'b0;
    reg rst_n = 1'b0;
    wire [{result.total_neurons - 1}:0] spikes;
    always #5 clk = ~clk;
    {result.module_name} dut (.clk(clk), .rst_n(rst_n), .en(1'b1),
        .I_ext_flat({{16'd{current}, 16'd{current}}}), .spike_bus(spikes));
    initial begin
        @(negedge clk) rst_n = 1'b1;
        repeat ({steps}) @(negedge clk) $display("%b", spikes);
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
    return ran.stdout.split()


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="iverilog/vvp not installed")
def test_a_large_noisy_network_spikes_like_its_direct_circuit(tmp_path: Path) -> None:
    """Seventy equal neurons with equal inputs differ by their noise alone, in both circuits."""
    graph = _network([40, 30])
    large = compile_network_to_fpga(graph, module_name="noisy_net")
    direct = compile_network_to_fpga(graph, module_name="noisy_net", interconnect="direct")
    assert (large.interconnect, direct.interconnect) == ("aer", "direct")

    raster = _raster(large, tmp_path / "large", 30)

    assert raster == _raster(direct, tmp_path / "direct", 30)
    assert len(raster) == 30
    assert len({"".join(column) for column in zip(*raster, strict=True)}) > 60


def test_the_streams_follow_the_place_of_a_neuron_in_the_network() -> None:
    """The second population goes on where the first one ended."""
    graph = _network([40, 30], stream=7)

    for interconnect in (None, "direct"):
        result = compile_network_to_fpga(graph, interconnect=interconnect)
        assert _streams(result) == list(range(7, 77))


@pytest.mark.parametrize(("size", "interconnect"), [(3, "direct"), (3, "folded"), (70, None)])
def test_a_stream_beyond_32_bits_is_refused_in_every_circuit(
    size: int, interconnect: str | None
) -> None:
    """The last neuron decides; it would share the numbers of stream zero."""
    fits = _network([size], stream=_LAST_STREAM - size + 1)
    result = compile_network_to_fpga(fits, interconnect=interconnect)
    assert str(_LAST_STREAM - size + 1) in result.top_module

    beyond = _network([size], stream=_LAST_STREAM - size + 2)
    with pytest.raises(ValueError, match=r"'noisy0': stream 4294967296 is outside 32 bits"):
        compile_network_to_fpga(beyond, interconnect=interconnect)


@pytest.mark.parametrize("build", [build_direct_interconnect, build_aer_interconnect])
def test_stated_module_defaults_have_to_name_every_parameter(build: Any) -> None:
    """A neuron would run with the module's value where its own is not compared."""
    graph = quantise_graph(_network([2], tau=np.array([3.0, 5.0])), _Q)
    stated = {"noisy_lif": {"tau": _Q.encode(3.0), "sigma": _Q.encode(1.5)}}

    top = build("net", graph, population_module_keys=["noisy_lif"], module_defaults=stated)
    assert [f"P_TAU(16'sd{_Q.encode(value)})" in top for value in (3.0, 5.0)] == [False, True]

    del stated["noisy_lif"]["tau"]
    with pytest.raises(ValueError, match="'noisy0': the defaults of module 'noisy_lif' do not"):
        build("net", graph, population_module_keys=["noisy_lif"], module_defaults=stated)
