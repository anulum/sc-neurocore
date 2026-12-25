# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Node names of a graph in its circuit

"""A NIR file comes from anywhere; the names in it write no Verilog of their own."""

from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from sc_neurocore.nir_bridge import (
    NetworkCompilationResult,
    NeuronGraph,
    compile_network_to_fpga,
    from_nir,
    from_scnetwork,
)
from sc_neurocore.nir_bridge.stdp import STDPRule
from tools.host_limits import time_limit

_NAME = "a\n    assign leak = 1;"


def _graph(name: str, width: int) -> Any:
    """Return two populations and, in a nested graph, a third; each is called ``name`` and a letter."""
    one = np.ones(width)

    def cells() -> Any:
        """Return neurons whose time constants differ, so that a folded circuit stores them."""
        tau = np.linspace(2, 4, width)
        return nir.LIF(tau=tau, r=one, v_leak=0 * one, v_threshold=one)

    def ends() -> dict[str, Any]:
        """Return the input and the output of a graph."""
        return {"input": nir.Input(np.array([width])), "output": nir.Output(np.array([width]))}

    weights = nir.Linear(np.eye(width))
    inner = {**ends(), f"{name} w": weights, f"{name} n": cells()}
    names = ["input", f"{name} w", f"{name} n", "output"]
    nested = nir.NIRGraph(nodes=inner, edges=list(zip(names, names[1:])), type_check=False)
    nodes = {**ends(), f"{name} a": cells(), "nested": nested, f"{name} b": cells()}
    names = ["input", f"{name} a", "nested", f"{name} b", "output"]
    return nir.NIRGraph(nodes=nodes, edges=list(zip(names, names[1:])), type_check=False)


def _sources(result: NetworkCompilationResult) -> dict[str, str]:
    """Return every Verilog text of a compiled network."""
    return {
        "top": result.top_module,
        "weights": result.weight_rom,
        **result.neuron_modules,
        **result.scnir_source_modules,
        **result.scnir_hierarchy_modules,
    }


_CIRCUITS = pytest.mark.parametrize(
    ("interconnect", "width", "circuit"),
    [("direct", 2, "direct"), ("folded", 2, "folded"), (None, 22, "aer")],
)


@_CIRCUITS
def test_a_line_break_in_a_node_name_stays_in_the_comment(
    interconnect: str | None, width: int, circuit: str, tmp_path: Path
) -> None:
    """The name of a node in a file is shown, but no line of the circuit is made of it."""
    nir.write(tmp_path / "graph.nir", _graph(_NAME, width))
    network: NeuronGraph = from_scnetwork(from_nir(nir.read(tmp_path / "graph.nir")))

    result = compile_network_to_fpga(network, interconnect=interconnect)

    assert result.interconnect == circuit
    sources = _sources(result)
    for name, text in sources.items():
        code = [line.split("//")[0] for line in text.splitlines()]
        assert not any("leak = 1" in line for line in code), name
    assert "leak = 1" in sources["top"] and "leak = 1" in sources["weights"]
    assert result.scnir_hierarchy_modules


@_CIRCUITS
def test_the_linter_finds_no_instruction_in_a_node_name(
    interconnect: str | None, width: int, circuit: str, tmp_path: Path
) -> None:
    """A tool reads a comment as an instruction when its first word is the name of the tool."""
    name = "verilator"
    network: NeuronGraph = from_scnetwork(from_nir(_graph(name, width)))

    result = compile_network_to_fpga(network, interconnect=interconnect)

    assert result.interconnect == circuit
    sources = _sources(result)
    lines = [line for text in sources.values() for line in text.splitlines()]
    comments = [line.partition("//")[2].split() for line in lines if "//" in line]
    assert any(name in words for words in comments)
    assert not [words for words in comments if words[:1] == [name]]
    files = [tmp_path / f"{module}.v" for module in sources]
    for path, text in zip(files, sources.values(), strict=True):
        path.write_text(text, encoding="utf-8")
    command = ["verilator", "--lint-only", "-Wno-fatal", *map(str, files)]
    lint = subprocess.run(
        command, capture_output=True, text=True, check=False, timeout=time_limit(120)
    )
    assert lint.returncode == 0, lint.stderr


def test_a_learning_connection_of_such_nodes_stays_in_the_comment() -> None:
    """The folded circuit names both ends above the weights that learn."""
    one = np.ones(2)
    cells = nir.LIF(tau=2 * one, r=one, v_leak=0 * one, v_threshold=one)
    nodes = {
        "input": nir.Input(np.array([2])),
        f"{_NAME} a": cells,
        "weights": nir.Linear(np.eye(2)),
        f"{_NAME} b": cells,
        "output": nir.Output(np.array([2])),
    }
    graph = nir.NIRGraph(nodes=nodes, edges=list(zip(nodes, list(nodes)[1:])), type_check=False)
    network: NeuronGraph = from_scnetwork(from_nir(graph))
    (connection,) = [c for c in network.connections if c.src == f"{_NAME} a"]
    connection.plasticity = STDPRule()

    top = compile_network_to_fpga(network, interconnect="folded").top_module

    code = [line.split("//")[0] for line in top.splitlines()]
    assert not any("leak = 1" in line for line in code)
    assert "// STDP on" in top
