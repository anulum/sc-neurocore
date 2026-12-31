# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NIR silicon mapping reports

"""Deterministic NIR silicon mapping reports for neuromorphic targets."""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from operator import index
from pathlib import Path
from typing import Any

import numpy as np

from sc_neurocore.nir_bridge.hardware_targets import (
    build_noise_annotation,
    get_hardware_profile,
)
from sc_neurocore.nir_bridge.refusals import NirRefusal

SCHEMA_VERSION = "sc-neurocore.nir-silicon-mapping.v1"
_DEFAULT_TARGETS = ("loihi2", "spinnaker2", "akida")
_NEURON_TYPES = frozenset({"CubaLI", "CubaLIF", "I", "IF", "LI", "LIF"})

_NODE_TYPE_ALIASES = {
    "_UnitDelayNode": "Delay",
    "SCAffineNode": "Affine",
    "SCAvgPool2dNode": "AvgPool2d",
    "SCConv1dNode": "Conv1d",
    "SCConv2dNode": "Conv2d",
    "SCCubaLINode": "CubaLI",
    "SCCubaLIFNode": "CubaLIF",
    "SCDelayNode": "Delay",
    "SCFlattenNode": "Flatten",
    "SCIFNode": "IF",
    "SCInputNode": "Input",
    "SCIntegratorNode": "I",
    "SCLIFNode": "LIF",
    "SCLINode": "LI",
    "SCLinearNode": "Linear",
    "SCOutputNode": "Output",
    "SCScaleNode": "Scale",
    "SCSubgraphNode": "NIRGraph",
    "SCMultiPortSubgraphNode": "NIRGraph",
    "SCThresholdNode": "Threshold",
    "SCSumPool2dNode": "SumPool2d",
}


@dataclass(frozen=True)
class SiliconMappingConfig:
    """Configuration for NIR silicon mapping report generation.

    Attributes
    ----------
    targets : tuple[str, ...], default=_DEFAULT_TARGETS
        Names of the hardware profiles to report on.
    bitstream_length : int, default=256
        Length of the stochastic bitstreams the network runs with.
    event_rate_hz : float, default=1000.0
        Assumed event rate, copied into the report.
    noise_observations : Mapping[str, Mapping[str, float]], default=field(default_factory=dict)
        Measured noise by target and channel.
    artefact_name : str, default="nir_silicon_mapping_report.json"
        File name of the written report.
    """

    targets: tuple[str, ...] = _DEFAULT_TARGETS
    bitstream_length: int = 256
    event_rate_hz: float = 1000.0
    noise_observations: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    artefact_name: str = "nir_silicon_mapping_report.json"

    def __post_init__(self) -> None:
        """Refuse an empty or unknown target and a length or rate without a meaning."""
        if not self.targets:
            raise ValueError("targets must not be empty")
        if self.bitstream_length <= 0:
            raise ValueError("bitstream_length must be positive")
        if self.event_rate_hz <= 0.0 or not math.isfinite(self.event_rate_hz):
            raise ValueError("event_rate_hz must be finite and positive")
        for target in self.targets:
            get_hardware_profile(target)


@dataclass(frozen=True)
class _GraphView:
    """The nodes, their order and the edges that a report reads."""

    nodes: dict[str, Any]
    order: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]


def build_silicon_mapping_report(
    source: Any,
    config: SiliconMappingConfig | None = None,
) -> dict[str, Any]:
    """Build a deterministic target-mapping report for a NIR network.

    Parameters
    ----------
    source : Any
        A ``nir.NIRGraph``, which is parsed first, a parsed network, or a mapping of node
        names to nodes. A node may be one of NIR, one of a parsed network, or a mapping with
        ``node_type`` and its sizes.
    config : SiliconMappingConfig | None, default=None
        Targets, bitstream length and measured noise; the default covers every target.

    Returns
    -------
    dict[str, Any]
        The report. ``abstract_neurons`` counts one lane for every value a node hands on,
        inputs and outputs included; ``model_neurons`` counts only neurons.

    Raises
    ------
    TypeError
        The source is neither a network nor a mapping.
    """
    cfg = config or SiliconMappingConfig()
    graph = _coerce_graph(source)
    node_payloads = [_node_payload(name, graph.nodes[name]) for name in graph.order]

    return {
        "schema_version": SCHEMA_VERSION,
        "source": {
            "node_count": len(graph.nodes),
            "edge_count": len(graph.edges),
            "topological_order": list(graph.order),
        },
        "targets": [
            _target_report(target, node_payloads, graph.edges, cfg) for target in cfg.targets
        ],
    }


def write_silicon_mapping_report(
    output_dir: str | Path,
    source: Any,
    config: SiliconMappingConfig | None = None,
) -> Path:
    """Write `nir_silicon_mapping_report.json` in deterministic form."""
    cfg = config or SiliconMappingConfig()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    path = output / cfg.artefact_name
    path.write_text(
        json.dumps(
            build_silicon_mapping_report(source, cfg), indent=2, sort_keys=True, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _coerce_graph(source: Any) -> _GraphView:
    """Read a network in any of the forms that a report takes."""
    nir = sys.modules.get("nir")
    if nir is not None and isinstance(source, nir.NIRGraph):
        # A raw graph exists only where NIR is installed; a written network needs neither.
        from sc_neurocore.nir_bridge.parser import from_nir

        source = from_nir(source)
    if isinstance(source, Mapping):
        nodes = _parsed_nodes(source)
        return _GraphView(nodes=nodes, order=tuple(sorted(nodes)), edges=())

    # The first order of a network puts a node into every feedback loop.
    raw_order = getattr(source, "topo_order", None)
    raw_nodes = getattr(source, "nodes", None)
    if not isinstance(raw_nodes, Mapping):
        raise TypeError("source must be a parsed NIR network or a mapping of node names to nodes")

    nodes = _parsed_nodes(raw_nodes)
    if raw_order is None:
        order = tuple(sorted(nodes))
    else:
        order = tuple(str(name) for name in raw_order if str(name) in nodes)
        missing = tuple(sorted(set(nodes) - set(order)))
        order = order + missing

    edges = tuple(
        (str(src), str(dst))
        for src, dst in getattr(source, "edges", ())
        if str(src) in nodes and str(dst) in nodes
    )
    return _GraphView(nodes=nodes, order=order, edges=edges)


def _parsed_nodes(nodes: Mapping[Any, Any]) -> dict[str, Any]:
    """Return the nodes by name, each node of NIR as the parser would hold it."""
    named = {str(name): node for name, node in nodes.items()}
    nir = sys.modules.get("nir")
    if nir is None:
        return named
    for name, node in named.items():
        if isinstance(node, nir.NIRGraph):
            named[name] = {"node_type": "NIRGraph", "network": node}
        elif isinstance(node, nir.NIRNode):
            from sc_neurocore.nir_bridge.node_map import map_node

            named[name] = map_node(name, node)
    return named


def _node_payload(name: str, node: Any) -> dict[str, Any]:
    """Return the type of a node and what it needs."""
    node_type = _node_type(node)
    return {
        "name": name,
        "node_type": node_type,
        "resource_estimate": _resource_estimate(name, node, node_type),
    }


def _node_type(node: Any) -> str:
    if isinstance(node, str):
        return node
    if isinstance(node, Mapping):
        value = node.get("node_type", node.get("type", "Unknown"))
        return str(value)
    raw = getattr(node, "nir_node_type", None)
    if raw is not None:
        return str(raw)
    return _NODE_TYPE_ALIASES.get(type(node).__name__, type(node).__name__)


def _resource_estimate(name: str, node: Any, node_type: str) -> dict[str, int]:
    """Count the lanes, the neurons, the synapses and the bytes of one node."""
    nested = _mapping_or_attr(node, "network")
    if nested is not None:
        return _nested_estimate(name, nested)
    weight_shape = _shape(name, node, "weight")
    weight_count = math.prod(weight_shape) if weight_shape else 0
    neurons = _count(name, "n_neurons", _mapping_or_attr(node, "n_neurons") or 0)
    lanes = neurons

    if weight_shape:
        lanes = max(neurons, weight_shape[0])
    elif node_type in {"Input", "Output"}:
        shape = _shape(name, node, "shape")
        lanes = math.prod(shape) if shape else 0
    elif node_type in {"SumPool2d", "AvgPool2d"}:
        weight_count = _kernel_elements(name, node)
        lanes = 1
    elif node_type in {"Flatten", "Delay"}:
        lanes = max(1, neurons)

    return {
        "abstract_neurons": lanes,
        "abstract_synapses": weight_count,
        "model_neurons": neurons if node_type in _NEURON_TYPES else 0,
        "state_bytes_estimate": lanes * 8,
        "weight_bytes_estimate": weight_count * 2,
    }


def _nested_estimate(name: str, network: Any) -> dict[str, int]:
    """Add up the nodes of a nested network, at every depth."""
    graph = _coerce_graph(network)
    inner = [
        _node_payload(f"{name}.{child}", graph.nodes[child])["resource_estimate"]
        for child in graph.order
    ]
    return {key: sum(estimate[key] for estimate in inner) for key in inner[0]}


def _target_report(
    target_id: str,
    node_payloads: list[dict[str, Any]],
    edges: tuple[tuple[str, str], ...],
    config: SiliconMappingConfig,
) -> dict[str, Any]:
    profile = get_hardware_profile(target_id)
    supported = set(profile.supported_nir_nodes)
    unsupported = set(profile.unsupported_nir_nodes)
    native_bitstream = config.bitstream_length in profile.sc_constraints.bitstream_lengths

    mapped_nodes = []
    for node in node_payloads:
        lowering, diagnostics = _lowering_result(
            node["node_type"], supported, unsupported, native_bitstream
        )
        mapped_nodes.append(
            {
                **node,
                "lowering": lowering,
                "diagnostics": diagnostics,
            }
        )

    summary = _summary(mapped_nodes, edges, native_bitstream)
    status = _status(summary)
    hooks = _noise_hooks(profile.sc_constraints.back_annotation_channels)
    payload = {
        "backend_status": profile.backend_status,
        "display_name": profile.display_name,
        "target_id": profile.target_id,
        "lowering_status": status,
        "summary": {
            **summary,
            "event_rate_hz": config.event_rate_hz,
            "selected_bitstream_length": config.bitstream_length,
        },
        "nodes": mapped_nodes,
        "fallback_requirements": _fallback_requirements(mapped_nodes, native_bitstream),
        "noise_back_annotation_hooks": hooks,
        "limitations": [
            "report is a deterministic planning artefact; no vendor SDK or hardware is invoked",
            "resource estimates are abstract graph estimates, not placement-legal hardware utilisation",
            "hardware-noise replay requires measured observations from the target platform",
        ],
    }

    observations = config.noise_observations.get(profile.target_id)
    if observations is not None:
        payload["noise_annotation"] = build_noise_annotation(
            profile.target_id, observations
        ).to_dict()
    return payload


def _lowering_result(
    node_type: str,
    supported: set[str],
    unsupported: set[str],
    native_bitstream: bool,
) -> tuple[str, list[str]]:
    diagnostics: list[str] = []
    if node_type in supported:
        lowering = "native"
        diagnostics.append("node supported by target manifest")
    elif node_type in unsupported:
        lowering = "fallback"
        diagnostics.append("node requires host-side or pre-lowering fallback")
    else:
        lowering = "unsupported"
        diagnostics.append("node type is not listed in the target manifest")

    if not native_bitstream:
        diagnostics.append("bitstream length requires resampling for this target")
    return lowering, diagnostics


def _summary(
    mapped_nodes: list[dict[str, Any]],
    edges: tuple[tuple[str, str], ...],
    native_bitstream: bool,
) -> dict[str, Any]:
    resources = [node["resource_estimate"] for node in mapped_nodes]
    return {
        "native_nodes": sum(1 for node in mapped_nodes if node["lowering"] == "native"),
        "fallback_nodes": sum(1 for node in mapped_nodes if node["lowering"] == "fallback"),
        "unsupported_nodes": sum(1 for node in mapped_nodes if node["lowering"] == "unsupported"),
        "native_bitstream_length": native_bitstream,
        "estimated_neurons": sum(int(item["abstract_neurons"]) for item in resources),
        "estimated_model_neurons": sum(int(item["model_neurons"]) for item in resources),
        "estimated_synapses": sum(int(item["abstract_synapses"]) for item in resources),
        "estimated_state_bytes": sum(int(item["state_bytes_estimate"]) for item in resources),
        "estimated_weight_bytes": sum(int(item["weight_bytes_estimate"]) for item in resources),
        "routing_edges": len(edges),
    }


def _status(summary: Mapping[str, Any]) -> str:
    if int(summary["unsupported_nodes"]) > 0:
        return "unsupported"
    if int(summary["fallback_nodes"]) > 0 or not bool(summary["native_bitstream_length"]):
        return "fallback_required"
    return "clean"


def _fallback_requirements(
    mapped_nodes: list[dict[str, Any]], native_bitstream: bool
) -> list[dict[str, str]]:
    requirements = [
        {
            "node": node["name"],
            "node_type": node["node_type"],
            "requirement": "pre-lower or host-side execute before silicon mapping",
        }
        for node in mapped_nodes
        if node["lowering"] in {"fallback", "unsupported"}
    ]
    if not native_bitstream:
        requirements.append(
            {
                "node": "*",
                "node_type": "SCBitstream",
                "requirement": "resample stochastic bitstreams to a target-supported length",
            }
        )
    return requirements


def _noise_hooks(channels: tuple[str, ...]) -> list[dict[str, Any]]:
    return [
        {
            "channel": channel,
            "requires_measured_hardware": True,
            "simulation_replay": "deterministic_seeded",
        }
        for channel in channels
    ]


def _mapping_or_attr(node: Any, key: str) -> Any:
    if isinstance(node, Mapping):
        return node.get(key)
    return getattr(node, key, None)


def _count(name: str, key: str, value: Any) -> int:
    """Return a whole number from zero on, or refuse the value of this node."""
    if isinstance(value, (float, np.floating)):
        count = int(value) if float(value).is_integer() else -1
    else:
        try:
            count = index(value)
        except TypeError:
            count = -1
    if count < 0:
        raise NirRefusal(
            f"node {name!r}: {key} has to consist of whole numbers from zero on, got {value!r}"
        )
    return count


def _shape(name: str, node: Any, key: str) -> tuple[int, ...]:
    """Return the shape that a node states, or that of the array it holds."""
    value = _mapping_or_attr(node, key)
    if isinstance(value, (tuple, list)):
        label = key if key == "shape" else f"{key}, read as a shape,"
        return tuple(_count(name, label, item) for item in value)
    return tuple(getattr(value, "shape", ()))


def _kernel_elements(name: str, node: Any) -> int:
    """Return how many values a pooling window reads; none where no window is stated."""
    kernel = _mapping_or_attr(node, "kernel_size")
    if kernel is None:
        return 0
    sides = kernel if isinstance(kernel, (tuple, list, np.ndarray)) else (kernel,)
    return math.prod(_count(name, "kernel_size", side) for side in sides)
