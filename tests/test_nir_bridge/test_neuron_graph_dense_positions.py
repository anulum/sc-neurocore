# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — which positions a convolution or pooling walks

"""Compare dense matrices with the simulation, and count the steps that make them."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import CodeType
from typing import Any

import nir
import numpy as np
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from sc_neurocore.nir_bridge import SCNetwork, from_nir, from_scnetwork, neuron_graph_dense
from sc_neurocore.nir_bridge.fpga_compiler import MAX_SYNTHESISABLE_SYNAPSES
from sc_neurocore.nir_bridge.neuron_graph import ConnectionSpec
from sc_neurocore.nir_bridge.node_map import (
    SCAvgPool2dNode,
    SCConv1dNode,
    SCConv2dNode,
    SCInputNode,
    SCLIFNode,
    SCOutputNode,
    SCSumPool2dNode,
)
from sc_neurocore.nir_bridge.refusals import NirRefusal

#: Length, kernel, stride, padding and dilation of one axis.
Axis = tuple[int, int, int, int, int]


@contextmanager
def _at_most(lines: int) -> Iterator[None]:
    """Stop the code that builds the matrices as soon as it has run more lines."""
    monitoring = sys.monitoring
    tool = next(number for number in range(6) if monitoring.get_tool(number) is None)
    counted = 0

    def count(code: CodeType, _line: int) -> object:
        nonlocal counted
        if code.co_filename != neuron_graph_dense.__file__:
            return monitoring.DISABLE
        counted += 1
        assert counted <= lines, f"more than {lines} lines ran"
        return None

    monitoring.use_tool_id(tool, "steps of the dense matrices")
    monitoring.register_callback(tool, monitoring.events.LINE, count)
    monitoring.set_events(tool, monitoring.events.LINE)
    try:
        yield
        assert counted, "no line of the module was seen"
    finally:
        monitoring.set_events(tool, monitoring.events.NO_EVENTS)
        monitoring.register_callback(tool, monitoring.events.LINE, None)
        monitoring.free_tool_id(tool)


def _file(path: Path, operator: nir.NIRNode, source: tuple[int, ...], *target: int) -> Path:
    """Write input, the operator, one population and output."""
    neuron = {name: np.ones(target) for name in ("tau", "r", "v_threshold")}
    neuron |= {name: np.zeros(target) for name in ("v_leak", "v_reset")}
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array(source)}),
            "wide": operator,
            "lif": nir.LIF(**neuron),
            "output": nir.Output(output_type={"output": np.array(target)}),
        },
        edges=[("input", "wide"), ("wide", "lif"), ("lif", "output")],
    )
    nir.write(path, graph)
    return path


def _network(node: Any, source: tuple[int, ...], outputs: int) -> SCNetwork:
    """Join one operator to a population without a file."""
    ones, zeros = np.ones(outputs), np.zeros(outputs)
    return SCNetwork(
        nodes={
            "input": SCInputNode("input", source),
            "wide": node,
            "lif": SCLIFNode("lif", outputs, ones, ones, zeros, ones, zeros),
            "output": SCOutputNode("output", (outputs,)),
        },
        edges=[("input", "wide"), ("wide", "lif"), ("lif", "output")],
        input_nodes=["input"],
        output_nodes=["output"],
    )


def _connection(path: Path) -> ConnectionSpec:
    """Lower the operator of a file under the limit that hardware has."""
    graph = from_scnetwork(from_nir(path), max_synapses=MAX_SYNTHESISABLE_SYNAPSES)
    return graph.connections[0]


@pytest.mark.parametrize("kind", [nir.SumPool2d, nir.AvgPool2d])
def test_a_window_larger_than_its_input_takes_as_many_steps_as_a_small_one(
    tmp_path: Path, kind: type[nir.NIRNode]
) -> None:
    """The steps follow the rows of the matrix and not the window that the file states."""
    side = 10**12
    window = {"kernel_size": np.array([side, side]), "stride": np.array([1, 1])}
    operator = kind(**window, padding=np.array([side // 2, side // 2]))
    path = _file(tmp_path / "wide.nir", operator, (1, 1, 1), 1, 2, 2)
    with _at_most(200):
        weights = _connection(path).weights
    share = 1.0 if kind is nir.SumPool2d else 1 / side**2
    np.testing.assert_allclose(weights, np.full((4, 1), share), rtol=1e-6)


def test_a_line_of_weights_longer_than_its_input_is_read_only_where_it_meets_it(
    tmp_path: Path,
) -> None:
    """Every output reads the one weight that lies over the input."""
    line = np.arange(1.0, 2001.0)
    plain: dict[str, Any] = {"stride": 1, "padding": 1999, "dilation": 1, "groups": 1}
    operator = nir.Conv1d(input_shape=1, weight=line.reshape(1, 1, -1), bias=np.zeros(1), **plain)
    path = _file(tmp_path / "line.nir", operator, (1, 1), 1, 2000)
    with _at_most(20 * 2000):
        weights = _connection(path).weights
    np.testing.assert_array_equal(weights, line[::-1].reshape(-1, 1))


def test_a_plane_of_weights_larger_than_its_input_is_read_only_where_it_meets_it(
    tmp_path: Path,
) -> None:
    """The same holds for both axes of a plane."""
    plane = np.arange(1.0, 10_001.0).reshape(1, 1, 100, 100)
    plain: dict[str, Any] = {"stride": 1, "padding": 99, "dilation": 1, "groups": 1}
    operator = nir.Conv2d(input_shape=(1, 1), weight=plane, bias=np.zeros(1), **plain)
    path = _file(tmp_path / "plane.nir", operator, (1, 1, 1), 1, 100, 100)
    with _at_most(20 * 10_000):
        weights = _connection(path).weights
    np.testing.assert_array_equal(weights, plane[0, 0, ::-1, ::-1].reshape(-1, 1))


def test_a_convolution_without_input_channels_is_bounded_by_its_rows() -> None:
    """Its matrix takes no memory, and yet each of its rows would be walked."""
    node = SCConv1dNode("wide", np.ones((1, 0, 1)), np.zeros(1), 1, 0, 1, 1, input_shape=10**12)
    with pytest.raises(NirRefusal, match="^node 'wide' becomes 1000000000000 x 0 weights"):
        from_scnetwork(_network(node, (0, 10**12), 1), max_synapses=MAX_SYNTHESISABLE_SYNAPSES)


@st.composite
def _axes(draw: st.DrawFn, *, dilated: bool = True) -> Axis:
    """Draw an axis on which at least one output exists, also with padding beyond the kernel."""
    length, kernel, stride = (draw(st.integers(1, 6)) for _ in range(3))
    padding = draw(st.integers(0, 8))
    dilation = draw(st.integers(1, 4)) if dilated else 1
    assume(length + 2 * padding >= dilation * (kernel - 1) + 1)
    return length, kernel, stride, padding, dilation


def _outputs(axis: Axis) -> int:
    """Return how many outputs an axis has."""
    length, kernel, stride, padding, dilation = axis
    return (length + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1


def _both_ways(node: Any, source: tuple[int, ...], outputs: int) -> tuple[Any, Any]:
    """Return what the dense matrix and the simulation make of one input."""
    connections = from_scnetwork(_network(node, source, outputs)).connections
    # Whole numbers keep every sum exact in both.
    values = np.random.default_rng(3).integers(-9, 10, size=source).astype(float)
    simulated = np.ravel(node.forward(values))
    if not connections:
        # The circuits feed the only input directly to its reader when the matrix is the identity.
        return values.ravel(), simulated
    dense = connections[0].weights.astype(float) @ values.ravel()
    if connections[0].bias is not None:
        dense = dense + connections[0].bias
    return dense, simulated


@settings(deadline=None)
@given(axis=_axes(), groups=st.integers(1, 3), channels=st.tuples(*[st.integers(1, 2)] * 2))
def test_a_line_becomes_the_matrix_of_its_simulation(
    axis: Axis, groups: int, channels: tuple[int, int]
) -> None:
    """Strides, dilations, groups and paddings of any size join the same values."""
    length, kernel, stride, padding, dilation = axis
    rows, columns = groups * channels[0], groups * channels[1]
    weight = np.random.default_rng(5).integers(-9, 10, size=(rows, channels[1], kernel))
    bias = np.arange(1.0, rows + 1)
    node = SCConv1dNode(
        "wide", weight.astype(float), bias, stride, padding, dilation, groups, input_shape=length
    )
    dense, simulated = _both_ways(node, (columns, length), rows * _outputs(axis))
    np.testing.assert_array_equal(dense, simulated)


@settings(deadline=None)
@given(y=_axes(), x=_axes(), groups=st.integers(1, 2), channels=st.tuples(*[st.integers(1, 2)] * 2))
def test_a_plane_becomes_the_matrix_of_its_simulation(
    y: Axis, x: Axis, groups: int, channels: tuple[int, int]
) -> None:
    """The two axes keep their own geometry."""
    rows, columns = groups * channels[0], groups * channels[1]
    weight = np.random.default_rng(7).integers(-9, 10, size=(rows, channels[1], y[1], x[1]))
    stride, padding, dilation = ((y[place], x[place]) for place in (2, 3, 4))
    bias = np.arange(1.0, rows + 1)
    node = SCConv2dNode(
        "wide", weight.astype(float), bias, stride, padding, dilation, groups, (y[0], x[0])
    )
    outputs = rows * _outputs(y) * _outputs(x)
    dense, simulated = _both_ways(node, (columns, y[0], x[0]), outputs)
    np.testing.assert_array_equal(dense, simulated)


@settings(deadline=None)
@given(
    kind=st.sampled_from([SCSumPool2dNode, SCAvgPool2dNode]),
    y=_axes(dilated=False),
    x=_axes(dilated=False),
    channels=st.integers(1, 3),
)
@example(kind=SCSumPool2dNode, y=(2, 1, 1, 0, 1), x=(3, 1, 1, 0, 1), channels=1)
def test_a_pooling_becomes_the_matrix_of_its_simulation(
    kind: type[SCSumPool2dNode] | type[SCAvgPool2dNode], y: Axis, x: Axis, channels: int
) -> None:
    """Each channel is pooled by itself."""
    source, target = (channels, y[0], x[0]), (channels, _outputs(y), _outputs(x))
    kernel, stride, padding = ((y[place], x[place]) for place in (1, 2, 3))
    node = kind("wide", kernel, stride, padding, source, target)
    dense, simulated = _both_ways(node, source, int(np.prod(target)))
    np.testing.assert_allclose(dense, simulated, rtol=1e-5, atol=1e-5)
