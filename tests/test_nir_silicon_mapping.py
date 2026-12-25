# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for NIR silicon mapping reports

"""Tests for deterministic NIR silicon mapping reports."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge import (
    SiliconMappingConfig,
    build_silicon_mapping_report,
    from_nir,
    write_silicon_mapping_report,
)
from sc_neurocore.nir_bridge.refusals import NirRefusal
from sc_neurocore.nir_bridge.silicon_mapping import SCHEMA_VERSION
from tests.nir_mapping_support import chain, dense_graph, leaky
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

WITHOUT_NIR = """
import json
from importlib.util import find_spec
from sc_neurocore.nir_bridge import build_silicon_mapping_report
nodes = {"dense": {"type": "Linear", "weight": (8, 4)}, "cells": {"type": "LIF", "n_neurons": 8}}
summary = build_silicon_mapping_report(nodes)["targets"][0]["summary"]
print(json.dumps({"nir": find_spec("nir") is not None, "neurons": summary["estimated_model_neurons"]}))
"""


@dataclass(frozen=True)
class ListedGraph:
    """A graph that a caller wrote down without the parser, with or without an order."""

    nodes: Mapping[str, object]
    edges: tuple[tuple[str, str], ...] = ()
    topo_order: tuple[str, ...] | None = None


class CustomLayer:
    """A layer of the caller's own that states which kind of node it is."""

    nir_node_type = "CustomPythonNode"


class BareLayer:
    """A layer that states nothing about itself."""


def _summary(source: object) -> dict[str, Any]:
    """Return the summary for one target."""
    report = build_silicon_mapping_report(source, SiliconMappingConfig(targets=("loihi2",)))
    summary: dict[str, Any] = report["targets"][0]["summary"]
    return summary


def _nodes(source: object) -> dict[str, dict[str, Any]]:
    """Return the entry of every node for one target."""
    report = build_silicon_mapping_report(source, SiliconMappingConfig(targets=("loihi2",)))
    return {node["name"]: node for node in report["targets"][0]["nodes"]}


def test_silicon_mapping_report_defaults_to_loihi_spinnaker_and_akida() -> None:
    """A network of supported nodes maps cleanly onto each target."""
    report = build_silicon_mapping_report(from_nir(dense_graph()))

    assert report["schema_version"] == SCHEMA_VERSION
    assert report["source"] == {
        "node_count": 4,
        "edge_count": 3,
        "topological_order": ["input", "dense", "lif", "output"],
    }
    assert [target["target_id"] for target in report["targets"]] == [
        "loihi2",
        "spinnaker2",
        "akida",
    ]
    for target in report["targets"]:
        assert target["lowering_status"] == "clean"
        assert target["summary"]["native_nodes"] == 4
        assert target["summary"]["estimated_neurons"] == 28
        assert target["summary"]["estimated_model_neurons"] == 8
        assert target["summary"]["estimated_synapses"] == 32
        assert target["summary"]["routing_edges"] == 3
        assert target["fallback_requirements"] == []
        assert target["noise_back_annotation_hooks"]


def test_akida_mapping_marks_delay_as_explicit_fallback() -> None:
    """A node that one target lacks is named with what to do."""
    report = build_silicon_mapping_report(
        {
            "input": {"node_type": "Input", "shape": (4,)},
            "delay": {"node_type": "Delay"},
            "conv": {"node_type": "Conv2d", "weight": (8, 4, 3, 3)},
        },
        SiliconMappingConfig(targets=("akida",)),
    )

    target = report["targets"][0]
    delay_node = next(node for node in target["nodes"] if node["name"] == "delay")
    conv_node = next(node for node in target["nodes"] if node["name"] == "conv")
    assert target["target_id"] == "akida"
    assert target["lowering_status"] == "fallback_required"
    assert delay_node["lowering"] == "fallback"
    assert conv_node["lowering"] == "native"
    assert target["fallback_requirements"] == [
        {
            "node": "delay",
            "node_type": "Delay",
            "requirement": "pre-lower or host-side execute before silicon mapping",
        }
    ]


def test_silicon_mapping_report_marks_known_fallback_nodes() -> None:
    """A node of the caller's own code runs on the host."""
    report = build_silicon_mapping_report(
        {
            "input": {"node_type": "Input", "shape": (1,)},
            "custom": {"node_type": "CustomPythonNode"},
        },
        SiliconMappingConfig(targets=("loihi2",)),
    )

    target = report["targets"][0]
    custom_node = next(node for node in target["nodes"] if node["name"] == "custom")
    assert target["lowering_status"] == "fallback_required"
    assert target["summary"]["fallback_nodes"] == 1
    assert custom_node["lowering"] == "fallback"
    assert target["fallback_requirements"] == [
        {
            "node": "custom",
            "node_type": "CustomPythonNode",
            "requirement": "pre-lower or host-side execute before silicon mapping",
        }
    ]


def test_silicon_mapping_report_marks_unknown_nodes_unsupported() -> None:
    """A node outside both lists of the target is unsupported."""
    report = build_silicon_mapping_report(
        {"threshold": {"node_type": "Threshold"}},
        SiliconMappingConfig(targets=("spinnaker2",)),
    )

    target = report["targets"][0]
    assert target["lowering_status"] == "unsupported"
    assert target["summary"]["unsupported_nodes"] == 1
    assert target["nodes"][0]["diagnostics"] == ["node type is not listed in the target manifest"]


def test_silicon_mapping_report_records_bitstream_resampling_requirement() -> None:
    """A length that the target lacks needs resampling."""
    report = build_silicon_mapping_report(
        from_nir(dense_graph()),
        SiliconMappingConfig(targets=("spinnaker2",), bitstream_length=1024),
    )

    target = report["targets"][0]
    assert target["lowering_status"] == "fallback_required"
    assert target["summary"]["native_bitstream_length"] is False
    assert target["fallback_requirements"] == [
        {
            "node": "*",
            "node_type": "SCBitstream",
            "requirement": "resample stochastic bitstreams to a target-supported length",
        }
    ]


def test_silicon_mapping_report_embeds_valid_noise_annotation() -> None:
    """Measured noise is carried with its target."""
    report = build_silicon_mapping_report(
        from_nir(dense_graph()),
        SiliconMappingConfig(
            targets=("loihi2",),
            noise_observations={"loihi2": {"spike_drop_rate": 0.001}},
        ),
    )

    assert report["targets"][0]["noise_annotation"]["observations"] == {"spike_drop_rate": 0.001}


@pytest.mark.parametrize(
    "config_kwargs, message",
    [
        ({"targets": ()}, "targets must not be empty"),
        ({"bitstream_length": 0}, "bitstream_length must be positive"),
        ({"event_rate_hz": math.inf}, "event_rate_hz must be finite and positive"),
        ({"targets": ("unknown",)}, "unknown neuromorphic target"),
    ],
)
def test_silicon_mapping_config_rejects_invalid_inputs(
    config_kwargs: dict[str, Any], message: str
) -> None:
    """A report without a target, a length or a finite rate has no meaning."""
    with pytest.raises((KeyError, ValueError), match=message):
        SiliconMappingConfig(**config_kwargs)


def test_write_silicon_mapping_report_writes_sorted_json(tmp_path: Path) -> None:
    """The file ends with a line end and holds the report."""
    path = write_silicon_mapping_report(
        tmp_path,
        from_nir(dense_graph()),
        SiliconMappingConfig(targets=("loihi2",)),
    )

    assert path == tmp_path / "nir_silicon_mapping_report.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["targets"][0]["target_id"] == "loihi2"
    assert path.read_text(encoding="utf-8").endswith("\n")


GRAPHS = {
    "dense": dense_graph(),
    "convolution": chain(
        (1, 8, 8),
        (4, 6, 6),
        filters=nir.Conv2d((8, 8), np.ones((4, 1, 3, 3)), 1, 0, 1, 1, np.zeros(4)),
        lif=leaky(4, 6, 6),
    ),
    "pooling": chain(
        (1, 8, 8),
        (1, 4, 4),
        pool=nir.SumPool2d(np.array([2, 2]), np.array([2, 2]), np.array([0, 0])),
    ),
    "nested": chain((4,), (8,), inner=dense_graph()),
}


@pytest.mark.parametrize("name", GRAPHS)
def test_a_graph_and_its_parsed_network_give_one_report(name: str) -> None:
    """A graph that was not parsed first reported no neuron at all."""
    graph = GRAPHS[name]
    assert build_silicon_mapping_report(graph) == build_silicon_mapping_report(from_nir(graph))


@pytest.mark.parametrize("name", GRAPHS)
def test_the_nodes_of_a_graph_count_as_the_graph_does(name: str) -> None:
    """A mapping of NIR nodes reported no neuron, and each of its nodes as supported."""
    graph = GRAPHS[name]
    whole, nodes = _nodes(graph), _nodes(graph.nodes)
    assert nodes == whole
    assert _nodes(ListedGraph(graph.nodes, tuple(graph.edges))) == whole
    summary = _summary(graph.nodes)
    assert summary == {**_summary(graph), "routing_edges": 0}


def test_nodes_of_nir_and_written_ones_may_stand_side_by_side() -> None:
    """Each node of a mapping is read in its own form."""
    mixed = {
        "cells": leaky(3),
        "core": dense_graph(),
        "own": {"type": "LIF", "n_neurons": 2},
        "word": "LIF",
        7: nir.Linear(np.ones((2, 3))),
    }
    counted = {name: node["resource_estimate"] for name, node in _nodes(mixed).items()}
    neurons = {name: estimate["model_neurons"] for name, estimate in counted.items()}
    assert neurons == {"7": 0, "cells": 3, "core": 8, "own": 2, "word": 0}
    assert counted["7"]["abstract_synapses"] == 6


def _loop() -> nir.NIRGraph:
    """Return four leaky neurons that feed themselves through sixteen weights."""
    graph = chain((4,), (4,), lif=leaky(4), back=nir.Linear(np.ones((4, 4))))
    edges = [("input", "lif"), ("lif", "back"), ("back", "lif"), ("lif", "output")]
    return nir.NIRGraph(nodes=graph.nodes, edges=edges)


@pytest.mark.parametrize(
    ("graph", "source", "delays"),
    [(_loop(), (5, 4), ["_delay_back_to_lif"]), (chain((4,), (4,), inner=_loop()), (3, 2), [])],
)
def test_the_first_report_of_a_network_shows_its_loops(
    graph: nir.NIRGraph, source: tuple[int, int], delays: list[str]
) -> None:
    """A loop counts with its unit delay, whether or not the network was used before."""
    network = from_nir(graph)
    report = build_silicon_mapping_report(network)
    assert build_silicon_mapping_report(network) == report
    assert (report["source"]["node_count"], report["source"]["edge_count"]) == source
    nodes = report["targets"][0]["nodes"]
    assert [node["name"] for node in nodes if node["node_type"] == "Delay"] == delays
    summary = report["targets"][0]["summary"]
    around = 0 if delays else 4 + 4
    assert summary["estimated_neurons"] == around + 4 + 4 + 4 + 4 + 1


@pytest.mark.parametrize(
    ("name", "lanes", "neurons", "synapses"),
    [
        ("dense", 4 + 8 + 8 + 8, 8, 32),
        ("convolution", 64 + 4 + 144 + 144, 144, 36),
        ("pooling", 64 + 1 + 16, 0, 4),
        ("nested", 4 + (4 + 8 + 8 + 8) + 8, 8, 32),
    ],
)
def test_lanes_neurons_and_synapses_are_counted(
    name: str, lanes: int, neurons: int, synapses: int
) -> None:
    """A nested network reported nothing of what it holds."""
    summary = _summary(GRAPHS[name])
    assert summary["estimated_neurons"] == lanes
    assert summary["estimated_model_neurons"] == neurons
    assert summary["estimated_synapses"] == synapses
    assert summary["estimated_state_bytes"] == 8 * lanes
    assert summary["estimated_weight_bytes"] == 2 * synapses


def test_every_kind_of_neuron_counts_as_a_neuron() -> None:
    """Integrators and leaky integrators hold a state as spiking neurons do."""
    ones, zeros = np.ones(3), np.zeros(3)
    current = {"tau_syn": ones, "tau_mem": ones, "r": ones, "v_leak": zeros}
    graph = chain(
        (3,),
        (3,),
        a=leaky(3),
        b=nir.IF(r=ones, v_threshold=ones),
        c=nir.LI(tau=ones, r=ones, v_leak=zeros),
        d=nir.I(r=ones),
        e=nir.CubaLIF(**current, v_threshold=ones),
        f=nir.CubaLI(**current),
        g=nir.Delay(ones),
        h=nir.Scale(ones),
    )
    counted = {
        name: node["resource_estimate"]["model_neurons"] for name, node in _nodes(graph).items()
    }
    assert counted == {
        **dict.fromkeys("abcdef", 3),
        **dict.fromkeys(["g", "h", "input", "output"], 0),
    }


def test_a_node_may_be_written_as_a_name_a_mapping_or_an_object() -> None:
    """The kind comes from the caller where the node is none of the parser's."""
    kinds = {
        name: (node["node_type"], node["lowering"])
        for name, node in _nodes(
            {
                "word": "LIF",
                "short": {"type": "Affine"},
                "nothing": {},
                "own": CustomLayer(),
                "bare": BareLayer(),
            }
        ).items()
    }
    assert kinds == {
        "bare": ("BareLayer", "unsupported"),
        "nothing": ("Unknown", "unsupported"),
        "own": ("CustomPythonNode", "fallback"),
        "short": ("Affine", "native"),
        "word": ("LIF", "native"),
    }


@pytest.mark.parametrize(
    ("node", "lanes", "synapses"),
    [
        ({"type": "Affine", "weight": np.ones((2, 3))}, 2, 6),
        ({"type": "Affine", "weight": [2, 3], "n_neurons": 5}, 5, 6),
        ({"type": "Affine", "weight": np.ones((0, 5))}, 0, 0),
        ({"type": "Input", "shape": (2, 0)}, 0, 0),
        ({"type": "Input"}, 0, 0),
        ({"type": "Delay", "n_neurons": 4}, 4, 0),
        ({"type": "Delay", "n_neurons": 4.0}, 4, 0),
        ({"type": "Affine", "weight": (np.float32(2.0), np.int8(3))}, 2, 6),
        ({"type": "Flatten"}, 1, 0),
        ({"type": "SumPool2d", "kernel_size": np.array([2, 3])}, 1, 6),
        ({"type": "AvgPool2d", "kernel_size": 4}, 1, 4),
        ({"type": "AvgPool2d"}, 1, 0),
    ],
)
def test_the_sizes_of_a_written_node(node: dict[str, object], lanes: int, synapses: int) -> None:
    """A window given as an array counted nothing, an empty matrix counted synapses."""
    estimate = _nodes({"node": node})["node"]["resource_estimate"]
    assert (estimate["abstract_neurons"], estimate["abstract_synapses"]) == (lanes, synapses)
    assert estimate["model_neurons"] == 0


@pytest.mark.parametrize(
    ("node", "reason"),
    [
        ({"weight": [[1, 2], [3, 4]]}, "weight, read as a shape, has {}, got [1, 2]"),
        ({"weight": (0.5, 0.25)}, "weight, read as a shape, has {}, got 0.5"),
        ({"type": "Input", "shape": (4, -1)}, "shape has {}, got -1"),
        ({"type": "LIF", "n_neurons": -3}, "n_neurons has {}, got -3"),
        ({"type": "LIF", "n_neurons": 2.7}, "n_neurons has {}, got 2.7"),
        ({"type": "LIF", "n_neurons": -1.0}, "n_neurons has {}, got -1.0"),
        ({"type": "LIF", "n_neurons": math.inf}, "n_neurons has {}, got inf"),
        ({"type": "LIF", "n_neurons": "4"}, "n_neurons has {}, got '4'"),
        ({"type": "SumPool2d", "kernel_size": (2, 1.5)}, "kernel_size has {}, got 1.5"),
    ],
)
def test_a_size_that_is_no_number_of_things_is_refused(
    node: dict[str, object], reason: str
) -> None:
    """Such sizes were cut to a whole number, counted as none or ended in a type error."""
    with pytest.raises(NirRefusal) as refused:
        _summary({"layer": node})
    expected = reason.format("to consist of whole numbers from zero on")
    assert str(refused.value) == f"node 'layer': {expected}"


@pytest.mark.parametrize(
    ("order", "expected"),
    [(None, ["a", "b", "c"]), (("c", "x", "a"), ["c", "a", "b"])],
)
def test_the_order_is_complete(order: tuple[str, ...] | None, expected: list[str]) -> None:
    """Nodes that the stated order leaves out follow by name."""
    graph = ListedGraph(
        dict.fromkeys("cab", "LIF"), (("a", "b"), ("b", "elsewhere"), ("x", "a")), order
    )
    source = build_silicon_mapping_report(graph)["source"]
    assert source == {"node_count": 3, "edge_count": 1, "topological_order": expected}


@pytest.mark.parametrize("source", ["LIF", 7, BareLayer()])
def test_a_source_without_nodes_is_refused(source: object) -> None:
    """Text and numbers hold no network."""
    with pytest.raises(TypeError, match="^source must be a parsed NIR network or a mapping"):
        build_silicon_mapping_report(source)


def test_a_written_network_needs_no_nir_package(tmp_path: Path) -> None:
    """The report is planned where the optional package was never installed."""
    python = reduced_interpreter(tmp_path / "plain", withheld=["nir"])
    assert run_in_reduced_interpreter(python, WITHOUT_NIR) == {"nir": False, "neurons": 8}
