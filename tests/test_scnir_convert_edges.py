# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for SC-NIR conversion config, stochastic sources and hierarchy edges

"""What the conversion of a hardware graph to SC-NIR refuses, and the names that it gives."""

from __future__ import annotations

from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.ir.scnir_convert import (
    SCNIRConversionConfig,
    _nth_prime,
    build_scnir_from_neuron_graph,
)
from sc_neurocore.ir.scnir_schema import SCNIRDocument, SCNIRValidationError
from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.neuron_graph import (
    ConnectionSpec,
    HierarchyInstanceSpec,
    NeuronGraph,
    NeuronSpec,
)

_LEARNING = {"rule": "online_o1"}


def _config(**overrides: Any) -> SCNIRConversionConfig:
    """Return a valid configuration with some fields replaced."""
    base: dict[str, Any] = {"bitstream_length": 1024, "data_width": 16, "fraction": 8}
    base.update(overrides)
    return SCNIRConversionConfig(**base)


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"bitstream_length": 0}, "bitstream_length must be a positive integer"),
        ({"data_width": 0}, "data_width must be a positive integer"),
        ({"fraction": -1}, "fraction must be a non-negative integer"),
        ({"fraction": 16}, "fraction must be smaller than data_width"),
        ({"accumulator_bits": 8}, "accumulator_bits must be greater"),
        ({"base_seed": -1}, "base_seed must fit in uint64"),
        ({"max_abs_correlation": 1.5}, "max_abs_correlation must be in"),
        ({"seed_domain": ""}, "seed_domain must be non-empty"),
        ({"producer": ""}, "producer must be non-empty"),
    ],
)
def test_conversion_config_validates_every_field(overrides: dict[str, Any], match: str) -> None:
    """Each SCNIRConversionConfig invariant rejects its out-of-range field."""
    with pytest.raises(ValueError, match=match):
        _config(**overrides)


def _graph(
    names: list[str],
    links: list[tuple[str, str]],
    *,
    neuron_type: str = "lif",
    instances: tuple[HierarchyInstanceSpec, ...] = (),
) -> NeuronGraph:
    """Return a graph of single neurons, linked with a weight of one each."""
    return NeuronGraph(
        populations=[NeuronSpec(name, neuron_type, 1) for name in names],
        connections=[ConnectionSpec(src, dst, np.ones((1, 1))) for src, dst in links],
        input_pop="input",
        output_pop=names[-1] if names else "input",
        hierarchy=instances,
    )


def _document(graph: NeuronGraph, **overrides: Any) -> SCNIRDocument:
    """Convert a graph with the valid configuration and its replaced fields."""
    return build_scnir_from_neuron_graph(graph, config=_config(**overrides))


def test_the_last_seed_is_given_and_none_after_it() -> None:
    """The streams of a document take one seed after the other, up to the largest of 64 bits."""
    largest = 2**64 - 1
    one = _document(_graph(["a"], []), base_seed=largest)
    assert one.streams[0].source.seed == largest
    with pytest.raises(ValueError, match="^source seed allocation exceeds uint64$"):
        _document(_graph(["a", "b"], []), base_seed=largest)


def test_each_stream_has_a_sobol_dimension_or_a_prime_base_of_its_own() -> None:
    """Two streams with one dimension or one base would be the same sequence."""
    graph = _graph(["a", "b", "c", "d"], [("a", "b")])
    sobol = [
        stream.source.sobol_dimension for stream in _document(graph, source_kind="sobol").streams
    ]
    halton = [
        stream.source.halton_base for stream in _document(graph, source_kind="halton").streams
    ]
    assert sobol == [1, 2, 3, 4, 5]
    assert halton == [2, 3, 5, 7, 11]


def test_there_is_no_prime_before_the_first() -> None:
    """No stream asks for it, because the streams are counted from one here."""
    with pytest.raises(ValueError, match="^prime index must be positive$"):
        _nth_prime(0)


def test_a_name_that_no_stream_may_carry_is_replaced() -> None:
    """A stream begins with a letter, so a number gets one, and a name without either is "stream"."""
    document = _document(_graph(["***", "123abc"], [("***", "123abc")]))
    names = [(stream.stream_id, stream.layer) for stream in document.streams]
    assert names == [
        ("pop.stream.spike", "***"),
        ("pop.s_123abc.spike", "123abc"),
        ("conn.stream_to_s_123abc.weight", "123abc"),
    ]


def test_a_connection_to_a_population_that_is_missing_is_refused() -> None:
    """The graph is made by hand; the reader of NIR files makes none like it."""
    with pytest.raises(ValueError, match="^Connection destination 'ghost' has no population"):
        _document(_graph(["a"], [("a", "ghost")]))


def test_an_instance_holds_the_streams_of_its_nodes_alone() -> None:
    """The state of its neuron and the weights into it are ports; those of another node are not."""
    inner = HierarchyInstanceSpec("sub", "submod", "sub__")
    graph = _graph(
        ["other", "sub__li"],
        [("input", "other"), ("other", "sub__li")],
        neuron_type="li",
        instances=(inner,),
    )
    (instance,) = _document(graph).hierarchy
    assert (instance.instance_id, instance.module_name) == ("sub", "submod")
    assert [(port.port_name, port.stream_id) for port in instance.ports] == [
        ("state_0", "pop.sub__li.state"),
        ("weight_0", "conn.other_to_sub__li.weight"),
    ]


def test_an_instance_without_a_stream_is_refused() -> None:
    """Its module would have no port."""
    empty = HierarchyInstanceSpec("inst0", "mod", "nomatch__")
    with pytest.raises(ValueError, match="^Hierarchy instance 'inst0' did not produce any"):
        _document(_graph(["a"], [], instances=(empty,)))


@pytest.mark.parametrize(
    ("links", "name", "weights"),
    [
        (
            [("input", "a"), ("a", "b")],
            "conn.a_to_bb.weight",
            "conn.input_to_a.weight, conn.a_to_b.weight",
        ),
        ([("input", "a")], "pop.a.spike", "conn.input_to_a.weight"),
        ([], "conn.a_to_b.weight", "none"),
        (
            [(f"in{at}", "a") for at in range(9)],
            "conn.in9_to_a.weight",
            ", ".join(f"conn.in{at}_to_a.weight" for at in range(8)) + ", …",
        ),
    ],
)
def test_learning_for_weights_that_the_graph_does_not_hold_is_refused(
    links: list[tuple[str, str]], name: str, weights: str
) -> None:
    """The document would say nothing of it, and the hardware would never learn."""
    with pytest.raises(SCNIRValidationError) as refused:
        _document(_graph(["a", "b"], links), online_learning={name: _LEARNING})
    assert str(refused.value) == (
        f"online_learning names {name!r}, which is no weight stream of this graph; "
        f"its weight streams are: {weights}"
    )


def test_the_compiler_refuses_learning_for_weights_that_it_does_not_build() -> None:
    """A misspelt name ends the compilation instead of giving hardware that never learns."""
    one = np.ones(1)
    graph = nir.NIRGraph(
        nodes={
            "input": nir.Input(np.array([1])),
            "weights": nir.Linear(0.5 * np.eye(1)),
            "cell": nir.LIF(tau=10 * one, r=one, v_leak=0 * one, v_threshold=one),
            "output": nir.Output(np.array([1])),
        },
        edges=[("input", "weights"), ("weights", "cell"), ("cell", "output")],
    )
    network = from_nir(graph)
    with pytest.raises(
        SCNIRValidationError, match="its weight streams are: conn.input_to_cell.weight$"
    ):
        network.to_hardware(online_learning={"conn.input_to_cel.weight": _LEARNING})
