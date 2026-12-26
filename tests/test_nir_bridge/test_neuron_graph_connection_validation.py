# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Weighted connection resolution contracts

"""Exercise widths and boundaries of connection paths through public conversion."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pytest

from sc_neurocore.nir_bridge import compile_network_to_fpga, from_scnetwork
from sc_neurocore.nir_bridge.neuron_graph import NeuronGraph
from sc_neurocore.nir_bridge.node_map import (
    SCAffineNode,
    SCDelayNode,
    SCFlattenNode,
    SCInputNode,
    SCLIFNode,
    SCScaleNode,
    SCThresholdNode,
)
from sc_neurocore.nir_bridge.parser import SCNetwork
from sc_neurocore.nir_bridge.refusals import NirRefusal


def _lif(name: str, width: int) -> SCLIFNode:
    """Build a deterministic parsed LIF node."""
    return SCLIFNode(
        name,
        width,
        tau=np.full(width, 20.0),
        r=np.ones(width),
        v_leak=np.zeros(width),
        v_threshold=np.ones(width),
        v_reset=np.zeros(width),
    )


def _affine(rows: int, columns: int) -> SCAffineNode:
    """Build a deterministic parsed affine node."""
    return SCAffineNode("affine", np.ones((rows, columns)), np.zeros(rows))


def _convert(path: list[Any], *more: tuple[str, str], extra: tuple[Any, ...] = ()) -> NeuronGraph:
    """Convert nodes that follow each other, with more nodes and edges beside them."""
    edges = [(left.name, right.name) for left, right in zip(path, path[1:])]
    nodes = {node.name: node for node in [*path, *extra]}
    return from_scnetwork(SCNetwork(nodes=nodes, edges=[*edges, *more]))


def _flatten(name: str, width: int) -> SCFlattenNode:
    """Build a flatten node that declares one width on both sides."""
    return SCFlattenNode(name, 0, -1, (width,), (width,))


@pytest.mark.parametrize(
    ("path", "reason"),
    [
        (
            [_flatten("flatten", 3), _affine(2, 3), _lif("lif", 2)],
            "Flatten node 'flatten' needs a signal of width 3 and gets width 2 from 'input'",
        ),
        (
            [_flatten("first", 2), _flatten("second", 3), _affine(2, 3), _lif("lif", 2)],
            "Flatten node 'second' needs a signal of width 3 and gets width 2 from 'input'",
        ),
        (
            [_affine(2, 3), _lif("lif", 2)],
            "weight node 'affine' needs a signal of width 3 and gets width 2 from 'input'",
        ),
        (
            [_affine(2, 2), _flatten("first", 2), _flatten("second", 3), _lif("lif", 3)],
            "Flatten node 'second' needs a signal of width 3 and gets width 2 from 'input'",
        ),
        (
            [_affine(3, 2), _lif("lif", 2)],
            "population 'lif' needs a signal of width 2 and gets width 3 from 'input'",
        ),
        (
            [_lif("lif", 1)],
            "population 'lif' needs a signal of width 1 and gets width 2 from 'input'",
        ),
    ],
)
def test_widths_must_agree_from_node_to_node(path: list[Any], reason: str) -> None:
    """Refuse the first node of a path that takes another number of values."""
    with pytest.raises(NirRefusal) as refused:
        _convert([SCInputNode("input", (2,)), *path])
    assert str(refused.value) == reason


def _input_without_shape() -> SCInputNode:
    """Build an input boundary whose optional logical shape is absent."""
    input_node = SCInputNode("input", (2,))
    cast(Any, input_node).shape = None
    return input_node


def test_source_with_unknown_shape_remains_resolvable() -> None:
    """Retain an input boundary whose optional logical shape is absent."""
    graph = _convert([_input_without_shape(), _affine(2, 2), _lif("lif", 2)])
    assert graph.connections[0].src == "input"


@pytest.mark.parametrize(
    ("node", "weights", "delay_steps", "source_threshold"),
    [
        (SCScaleNode("node", np.array([2.0, 3.0])), [[2.0, 0.0], [0.0, 3.0]], 0, None),
        (SCThresholdNode("node", np.array([2.0, 3.0])), [[1.0, 0.0], [0.0, 1.0]], 0, [2.0, 3.0]),
        (SCDelayNode("node", np.array([2, 3])), [[1.0, 0.0], [0.0, 1.0]], (2, 3), None),
        (SCScaleNode("node", np.array([2.0])), [[2.0, 0.0], [0.0, 2.0]], 0, None),
        (SCThresholdNode("node", np.array([2.0])), [[1.0, 0.0], [0.0, 1.0]], 0, [2.0, 2.0]),
        (SCDelayNode("node", np.array([2])), [[1.0, 0.0], [0.0, 1.0]], 2, None),
    ],
)
def test_a_vector_tells_the_width_of_a_source_without_a_shape(
    node: Any,
    weights: list[list[float]],
    delay_steps: int | tuple[int, ...],
    source_threshold: list[float] | None,
) -> None:
    """Take the width from the node behind such a source, or from the population."""
    graph = _convert([_input_without_shape(), node, _lif("lif", 2)])

    connection = graph.connections[0]
    threshold = connection.source_threshold
    assert connection.weights.tolist() == weights
    assert connection.delay_steps == delay_steps
    assert (None if threshold is None else threshold.tolist()) == source_threshold


def test_two_widths_of_a_source_without_a_shape_are_refused() -> None:
    """Keep the weights of both widths apart, so that the compiler names the contradiction."""
    graph = _convert(
        [_input_without_shape(), _affine(3, 2), _lif("lif", 3)],
        ("input", "lif"),
    )
    assert [connection.weights.shape for connection in graph.connections] == [(3, 2), (3, 3)]
    reason = "External source 'input' is used with inconsistent widths 2 and 3"
    with pytest.raises(NirRefusal, match=reason):
        compile_network_to_fpga(graph)


def test_scale_with_two_sources_scales_their_sum() -> None:
    """Give each of two sources its own connection with the weights of the path."""
    scale = SCScaleNode("scale", np.array([2.0, 3.0]))
    graph = _convert(
        [SCInputNode("left", (2,)), scale, _affine(2, 2), _lif("lif", 2)],
        ("right", "scale"),
        extra=(SCInputNode("right", (2,)),),
    )
    weights = {connection.src: connection.weights.tolist() for connection in graph.connections}
    assert weights == {"left": [[2.0, 3.0]] * 2, "right": [[2.0, 3.0]] * 2}


def test_scale_with_two_readers_feeds_both_populations() -> None:
    """Give each reader of a path its own copy of the weights."""
    scale = SCScaleNode("scale", np.array([2.0, 3.0]))
    graph = _convert(
        [SCInputNode("input", (2,)), _affine(2, 2), scale, _lif("left", 2)],
        ("scale", "right"),
        extra=(_lif("right", 2),),
    )
    weights = {connection.dst: connection.weights.tolist() for connection in graph.connections}
    assert weights == {"left": [[2.0, 2.0], [3.0, 3.0]], "right": [[2.0, 2.0], [3.0, 3.0]]}


def test_destination_scale_preserves_absent_affine_bias() -> None:
    """Scale weight rows while retaining a genuinely absent optional bias."""
    affine = _affine(2, 2)
    cast(Any, affine).bias = None
    scale = SCScaleNode("scale", np.array([2.0, 3.0]))
    graph = _convert([SCInputNode("input", (2,)), affine, scale, _lif("lif", 2)])
    assert graph.connections[0].bias is None
    np.testing.assert_array_equal(graph.connections[0].weights, [[2.0, 2.0], [3.0, 3.0]])
