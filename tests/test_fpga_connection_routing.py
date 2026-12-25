# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA connection-routing contract tests

"""Validate connection layouts and delays through the public FPGA compiler."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.ir.scnir_schema import (
    SCNIRDocument,
    SCNIRHierarchyInstance,
    SCNIRHierarchyPort,
)
from sc_neurocore.nir_bridge import compile_network_to_fpga
from sc_neurocore.nir_bridge.fpga_aer_interconnect import build_aer_interconnect
from sc_neurocore.nir_bridge.fpga_direct_interconnect import build_direct_interconnect
from sc_neurocore.nir_bridge.fpga_folded_interconnect import build_folded_interconnect
from sc_neurocore.nir_bridge.fpga_scnir_hierarchy import build_scnir_hierarchy_modules
from sc_neurocore.nir_bridge.neuron_graph import ConnectionSpec, NeuronGraph, NeuronSpec
from sc_neurocore.nir_bridge.quantise_params import quantise_graph
from sc_neurocore.nir_bridge.refusals import NirRefusal


def _graph(
    connections: list[ConnectionSpec],
    populations: list[NeuronSpec] | None = None,
) -> NeuronGraph:
    """Build a compiler-ready graph around the supplied connection contracts."""
    pops = populations or [NeuronSpec("dst", "lif", 2)]
    return NeuronGraph(
        populations=pops,
        connections=connections,
        input_pop="stim",
        output_pop=pops[-1].name,
    )


def test_rejects_non_matrix_weights_before_scnir_lowering() -> None:
    """A vector of weights names no source and destination."""
    graph = _graph([ConnectionSpec("stim", "dst", np.ones(2, dtype=np.float32))])

    with pytest.raises(ValueError, match="weights must be a 2-D matrix"):
        compile_network_to_fpga(graph, interconnect="direct")


def test_rejects_connection_to_unknown_population() -> None:
    """A connection has to end in a population of the network."""
    connection = ConnectionSpec("stim", "missing", np.ones((2, 1), dtype=np.float32))

    with pytest.raises(ValueError, match="is not a neuron population"):
        compile_network_to_fpga(_graph([connection]), interconnect="direct")


@pytest.mark.parametrize(
    ("delay_steps", "message"),
    [
        (-1, "must be non-negative"),
        (1025, "above the synthesis guard"),
        ((0,), "vector length 1"),
        ((0, -1), "must be non-negative"),
        ((0, 1025), "above the synthesis guard"),
    ],
)
def test_rejects_invalid_delay_vectors(
    delay_steps: int | tuple[int, ...],
    message: str,
) -> None:
    """A delay is not negative, has a buffer and fits the source columns."""
    connection = ConnectionSpec(
        "stim",
        "dst",
        np.ones((2, 2), dtype=np.float32),
        delay_steps=delay_steps,
    )

    with pytest.raises(ValueError, match=message):
        compile_network_to_fpga(_graph([connection]), interconnect="direct")


@pytest.mark.parametrize(
    ("delay", "shown"),
    [(1.7, "1.7"), ((1, 1.5), "1.5"), (float("nan"), "nan"), (True, "True"), (("2", 1), "2")],
)
def test_a_delay_is_a_whole_number_of_steps(delay: Any, shown: str) -> None:
    """A delay of 1.7 steps became one step in the circuit without a word."""
    with pytest.raises(NirRefusal) as refused:
        ConnectionSpec("stim", "dst", np.ones((2, 2)), delay_steps=delay)
    assert str(refused.value) == (
        f"Connection stim->dst: delay_steps must be whole numbers of steps, got {shown}"
    )


@pytest.mark.parametrize(
    ("delay", "steps"),
    [
        (np.int64(3), 3),
        (np.float32(3.0), 3),
        (np.array(3), 3),
        (np.array([3, 0]), (3, 0)),
        ([3.0, np.int8(0)], (3, 0)),
        (2**70, 2**70),
    ],
)
def test_every_form_of_a_number_of_steps_is_held_as_int(delay: Any, steps: Any) -> None:
    """A NumPy number for two source columns was read as a vector of one."""
    held = ConnectionSpec("stim", "dst", np.ones((2, 2)), delay_steps=delay).delay_steps
    assert held == steps
    assert {type(step) for step in (held if isinstance(held, tuple) else (held,))} == {int}


@pytest.mark.parametrize("delay", [2**70, (0, 2**70)])
def test_a_delay_beyond_every_buffer_meets_the_guard(delay: Any) -> None:
    """A delay that no machine word holds ended in an overflow fault as a vector."""
    graph = _graph([ConnectionSpec("stim", "dst", np.ones((2, 2)), delay_steps=delay)])
    with pytest.raises(ValueError, match="above the synthesis guard 1024"):
        compile_network_to_fpga(graph, interconnect="direct")


def test_one_delay_for_all_columns_equals_the_same_delay_for_each() -> None:
    """Both forms give the same circuit, up to the longest delay that is allowed."""
    delays: list[Any] = [1024, (1024, 1024), np.array([1024.0, 1024.0]), (1024, 1023)]
    circuits = [
        compile_network_to_fpga(
            _graph(
                [
                    ConnectionSpec("stim", "src", np.ones((2, 2))),
                    ConnectionSpec("src", "dst", np.ones((2, 2)), delay_steps=delay),
                ],
                [NeuronSpec("src", "lif", 2), NeuronSpec("dst", "lif", 2)],
            ),
            interconnect="direct",
        ).top_module
        for delay in delays
    ]
    assert circuits[0] == circuits[1] == circuits[2] != circuits[3]


@pytest.mark.parametrize("width", [0, -3])
@pytest.mark.parametrize(
    "build", [build_direct_interconnect, build_folded_interconnect, build_aer_interconnect]
)
def test_every_interconnect_refuses_a_word_without_bits(
    build: Callable[..., object], width: int
) -> None:
    """No builder reaches the literal writer with such a width; its own guard repeats the rule."""
    graph = _graph([ConnectionSpec("stim", "dst", np.ones((2, 2)), bias=np.ones(2))])
    quantised = quantise_graph(graph, Q88(data_width=16, fraction=8))
    with pytest.raises(ValueError, match="width must be positive"):
        build("top", quantised, data_width=width, fraction=0)


def test_a_port_of_less_than_one_bit_is_refused() -> None:
    """A caller that divides a width by hand can end with a part of a bit, which no wire has."""
    port: dict[str, Any] = {
        "port_name": "weight",
        "direction": "output",
        "stream_id": "conn.stim_to_dst.weight",
        "signal_kind": "weight",
        "bit_width": 4 / 8,
    }
    instance = SCNIRHierarchyInstance("weights", "weight_rom", (SCNIRHierarchyPort(**port),))
    document = SCNIRDocument("test", (), (instance,))
    with pytest.raises(ValueError, match=r"^a Verilog literal needs at least one bit, not 0\.5$"):
        build_scnir_hierarchy_modules(document, weight_literals={port["stream_id"]: (1,)})


def test_rejects_connections_without_source_columns() -> None:
    """An external source without a column has no lane on the input bus."""
    connection = ConnectionSpec("stim", "dst", np.ones((2, 0), dtype=np.float32))

    with pytest.raises(ValueError, match="no external source columns"):
        compile_network_to_fpga(_graph([connection]), interconnect="direct")


def test_rejects_zero_width_internal_population_source() -> None:
    """A population without a neuron drives no connection."""
    populations = [NeuronSpec("source", "lif", 0), NeuronSpec("dst", "lif", 2)]
    connection = ConnectionSpec("source", "dst", np.ones((2, 0), dtype=np.float32))

    with pytest.raises(ValueError, match="source width must be positive"):
        compile_network_to_fpga(_graph([connection], populations), interconnect="direct")


def test_rejects_inconsistent_reused_external_source_width() -> None:
    """One external source has one width in every connection."""
    populations = [NeuronSpec("left", "lif", 1), NeuronSpec("right", "lif", 1)]
    connections = [
        ConnectionSpec("stim", "left", np.ones((1, 1), dtype=np.float32)),
        ConnectionSpec("stim", "right", np.ones((1, 2), dtype=np.float32)),
    ]

    with pytest.raises(ValueError, match="inconsistent widths 1 and 2"):
        compile_network_to_fpga(_graph(connections, populations), interconnect="direct")


def test_external_input_manifest_preserves_first_seen_lane_order() -> None:
    """The lanes follow the order in which the connections name their sources."""
    populations = [NeuronSpec("left", "lif", 1), NeuronSpec("right", "lif", 1)]
    connections = [
        ConnectionSpec("beta", "left", np.ones((1, 2), dtype=np.float32)),
        ConnectionSpec("beta", "right", np.ones((1, 2), dtype=np.float32)),
        ConnectionSpec("alpha", "right", np.ones((1, 1), dtype=np.float32)),
    ]

    result = compile_network_to_fpga(_graph(connections, populations), interconnect="direct")

    assert [entry.as_dict() for entry in result.scnir_external_inputs] == [
        {"source": "beta", "offset": 0, "width": 2},
        {"source": "alpha", "offset": 2, "width": 1},
    ]
