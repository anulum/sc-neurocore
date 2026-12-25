# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the size of a lowered operator is checked first

"""Lower convolutions and poolings that are small in their file and large as a matrix."""

from __future__ import annotations

import itertools
import tracemalloc
from pathlib import Path

import nir
import numpy as np
import pytest

from sc_neurocore._host_memory import host_memory_share
from sc_neurocore.cli import main
from sc_neurocore.nir_bridge import SCNetwork, from_nir, from_scnetwork
from sc_neurocore.nir_bridge.fpga_compiler import MAX_SYNTHESISABLE_SYNAPSES
from sc_neurocore.nir_bridge.neuron_graph_dense import DenseRoom
from sc_neurocore.nir_bridge.node_map import SCConv1dNode, SCInputNode, SCLIFNode, SCOutputNode
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests.nir_file_support import wide_graph


def _two_convolutions() -> nir.NIRGraph:
    """Return a chain of two convolutions of 8 by 10 and 6 by 8 weights and a plain weight."""

    def convolution(length: int) -> nir.Conv1d:
        return nir.Conv1d(
            input_shape=length,
            weight=np.ones((1, 1, 3)),
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=np.zeros(1),
        )

    def population(shape: tuple[int, ...]) -> nir.LIF:
        ones, zeros = np.ones(shape), np.zeros(shape)
        return nir.LIF(tau=ones, r=ones, v_leak=zeros, v_threshold=ones, v_reset=zeros)

    return nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1, 10])}),
            "first": convolution(10),
            "a": population((1, 8)),
            "second": convolution(8),
            "b": population((1, 6)),
            "flat": nir.Flatten(input_type={"input": np.array([1, 6])}, start_dim=0, end_dim=-1),
            "plain": nir.Linear(weight=np.ones((50, 6))),
            "c": population((50,)),
            "output": nir.Output(output_type={"output": np.array([50])}),
        },
        edges=[
            ("input", "first"),
            ("first", "a"),
            ("a", "second"),
            ("second", "b"),
            ("b", "flat"),
            ("flat", "plain"),
            ("plain", "c"),
            ("c", "output"),
        ],
    )


def test_the_connections_of_one_network_share_one_limit() -> None:
    """The weights of a plain weight node count with those of the two convolutions."""
    network = from_nir(_two_convolutions())
    graph = from_scnetwork(network, max_synapses=80 + 48 + 300)
    assert [connection.weights.shape for connection in graph.connections] == [
        (8, 10),
        (6, 8),
        (50, 6),
    ]
    with pytest.raises(
        NirRefusal,
        match="^connection 'b'->'c' becomes 50 x 6 weights, and this network may hold 299 more$",
    ):
        from_scnetwork(network, max_synapses=80 + 48 + 299)


def test_the_matrices_of_one_network_share_one_limit() -> None:
    """The second convolution is refused before any connection is made."""
    with pytest.raises(
        NirRefusal,
        match="^node 'second' becomes 6 x 8 weights, and this network may hold 47 more$",
    ):
        from_scnetwork(from_nir(_two_convolutions()), max_synapses=80 + 47)


def _read_by_many(width: int, readers: int) -> SCNetwork:
    """Return a weight of one row that every population of one neuron reads."""
    one = np.ones(1)
    names = [f"reader{index}" for index in range(readers)]
    neuron = nir.LIF(tau=5 * one, r=one, v_leak=0 * one, v_threshold=one)
    return from_nir(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([width])}),
                "shared": nir.Linear(weight=np.ones((1, width))),
                **dict.fromkeys(names, neuron),
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[
                ("input", "shared"),
                *(("shared", name) for name in names),
                (names[0], "output"),
            ],
        )
    )


def test_a_weight_counts_for_every_population_that_reads_it() -> None:
    """Each reader gets weights of its own, so the refusal comes before they are made."""
    network = _read_by_many(100_000, 300)
    tracemalloc.start()
    try:
        with pytest.raises(
            NirRefusal,
            match="^connection 'input'->'reader10' becomes 1 x 100000 weights, and this network "
            "may hold 48576 more$",
        ):
            network.to_hardware()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 10 * MAX_SYNTHESISABLE_SYNAPSES


def test_the_matrices_and_the_connections_share_the_memory_of_the_host() -> None:
    """What the matrices took is missing for the connections, but a stated limit is not."""
    of_the_host = DenseRoom(None)
    before = of_the_host.left
    of_the_host.zeros("wide", 10, 20)
    assert of_the_host.for_connections().left == before - 200
    stated = DenseRoom(300)
    stated.zeros("wide", 10, 20)
    assert (stated.left, stated.for_connections().left) == (100, 300)


def test_the_weights_of_one_network_fill_no_more_than_the_share_of_the_host() -> None:
    """The limit counts weights, and the share of the memory is stated in bytes."""
    of_the_host = DenseRoom(None)
    first = of_the_host.zeros("first", 1, 1)
    of_the_host.take("the rest", (host_memory_share() // first.nbytes - 1,))
    with pytest.raises(NirRefusal, match="^one more becomes 1 weights, .* may hold 0 more$"):
        of_the_host.take("one more", (1,))


@pytest.mark.parametrize(
    ("kind", "shape"),
    [
        ("Conv1d", "1001 x 2000"),
        ("Conv2d", "961 x 1600"),
        ("SumPool2d", "1681 x 3600"),
        ("AvgPool2d", "1681 x 3600"),
    ],
)
def test_hardware_refuses_an_operator_before_its_matrix_exists(kind: str, shape: str) -> None:
    """The limit is the largest weight ROM, and the simulation has no such limit."""
    network = from_nir(wide_graph(kind))
    with pytest.raises(NirRefusal) as refusal:
        network.to_hardware()
    assert str(refusal.value) == (
        f"node 'wide' becomes {shape} weights, and this network may hold 1048576 more"
    )


def test_the_command_line_refuses_the_operator_as_well(tmp_path: Path) -> None:
    """``compile-nir`` builds the graph on its own way and has the same limit."""
    path = tmp_path / "wide.nir"
    nir.write(path, wide_graph("Conv1d"))
    with pytest.raises(NirRefusal, match="node 'wide' becomes 1001 x 2000 weights"):
        main(["compile-nir", str(path), "-o", str(tmp_path / "build")])


def test_the_memory_of_the_host_limits_a_graph_without_a_stated_limit() -> None:
    """A matrix of 10**16 weights is refused on every host, also when nothing is compiled."""
    one, zero = np.ones(1), np.zeros(1)
    network = SCNetwork(
        nodes={
            "input": SCInputNode("input", (10**8,)),
            "wide": SCConv1dNode("wide", np.ones((1, 1, 1)), zero, 1, 0, 1, 1, input_shape=10**8),
            "lif": SCLIFNode("lif", 1, one, one, zero, one, zero),
            "output": SCOutputNode("output", (1,)),
        },
        edges=[("input", "wide"), ("wide", "lif"), ("lif", "output")],
        input_nodes=["input"],
        output_nodes=["output"],
    )
    with pytest.raises(NirRefusal, match="^node 'wide' becomes 100000000 x 100000000 weights"):
        from_scnetwork(network)


def test_the_edges_of_a_nested_graph_share_the_names_of_its_nodes() -> None:
    """The name of the nested graph is copied to its nodes, not to every end of their edges."""
    neuron = nir.LIF(tau=np.ones(1), r=np.ones(1), v_leak=np.zeros(1), v_threshold=np.ones(1))
    names = [f"n{index}" for index in range(30)]
    core = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1])}),
            **dict.fromkeys(names, neuron),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[
            ("input", names[0]),
            *itertools.combinations(names, 2),
            (names[-1], "output"),
        ],
    )
    long = "c" * 20_000
    network = from_nir(
        nir.NIRGraph(
            nodes={
                "input": nir.Input(input_type={"input": np.array([1])}),
                long: core,
                "output": nir.Output(output_type={"output": np.array([1])}),
            },
            edges=[("input", long), (long, "output")],
        )
    )
    tracemalloc.start()
    try:
        graph = from_scnetwork(network)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert [population.name for population in graph.populations] == [
        f"{long}__{name}" for name in names
    ]
    assert peak < 5_000_000
