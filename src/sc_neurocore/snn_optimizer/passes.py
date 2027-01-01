# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SNN optimisation passes

"""Composable optimisation passes for SNN computation graphs.

Each pass takes an :class:`SNNGraph`, transforms it and reports what changed. The passes remove
neurons that do not fire, neurons that repeat another one, and linear layers that can be multiplied
into the next one. The last layer holds the outputs of the network and always keeps its neurons.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


#: The ``neuron_type`` of a layer without spikes: each neuron hands on its weighted sum unchanged.
LINEAR = "linear"


@dataclass
class LayerNode:
    """One layer in the SNN computation graph.

    ``weights`` has one row for each neuron and one column for each input. ``neuron_type`` names the
    model of the neurons; ``"linear"`` stands for a layer that has no threshold and no spikes.
    """

    name: str
    n_inputs: int
    n_neurons: int
    weights: np.ndarray[Any, Any]
    neuron_type: str = "LIF"
    firing_rates: np.ndarray[Any, Any] | None = None

    @property
    def n_params(self) -> int:
        """Number of weights in the layer."""
        return self.weights.size


@dataclass
class SNNGraph:
    """SNN computation graph: sequence of layers."""

    layers: list[LayerNode] = field(default_factory=list)

    @property
    def total_params(self) -> int:
        """Number of weights over all layers."""
        return sum(layer.n_params for layer in self.layers)

    @property
    def total_neurons(self) -> int:
        """Number of neurons over all layers."""
        return sum(layer.n_neurons for layer in self.layers)

    def copy(self) -> SNNGraph:
        """Return a copy whose layers hold copies of the weights and firing rates."""
        return SNNGraph(
            layers=[
                LayerNode(
                    name=l.name,
                    n_inputs=l.n_inputs,
                    n_neurons=l.n_neurons,
                    weights=l.weights.copy(),
                    neuron_type=l.neuron_type,
                    firing_rates=l.firing_rates.copy() if l.firing_rates is not None else None,
                )
                for l in self.layers
            ]
        )


@dataclass
class PassResult:
    """Result of one optimisation pass."""

    name: str
    neurons_removed: int = 0
    layers_fused: int = 0
    params_before: int = 0
    params_after: int = 0


@dataclass
class OptimizationReport:
    """Report from running all optimisation passes."""

    pass_results: list[PassResult] = field(default_factory=list)
    params_before: int = 0
    params_after: int = 0
    neurons_before: int = 0
    neurons_after: int = 0

    @property
    def compression_ratio(self) -> float:
        """Parameters before over parameters after; 0 when no parameter remains."""
        if self.params_after == 0:
            return 0.0
        return self.params_before / self.params_after

    def summary(self) -> str:
        """Return a text summary: the totals, then one line per pass."""
        lines = [
            f"SNN Optimizer: {self.params_before} -> {self.params_after} params "
            f"({self.compression_ratio:.2f}x compression)",
            f"  Neurons: {self.neurons_before} -> {self.neurons_after}",
        ]
        for pr in self.pass_results:
            lines.append(
                f"  [{pr.name}] removed {pr.neurons_removed} neurons, "
                f"fused {pr.layers_fused} layers"
            )
        return "\n".join(lines)


def dead_neuron_elimination(graph: SNNGraph, threshold: float = 0.001) -> PassResult:
    """Remove neurons that never fire.

    A neuron without spikes adds nothing to the next layer, so its row and its column in the next
    layer go together. A neuron that fires less than ``threshold`` but more than never is removed as
    well, and its few spikes are lost. A neuron whose rate is not a number stays. So do all neurons
    of a linear layer, which hand on their sum without a spike, and all neurons of the last layer.

    Parameters
    ----------
    graph : SNNGraph
        The network, changed in place. A layer without ``firing_rates`` is left alone.
    threshold : float, default=0.001
        Highest firing rate of a neuron that is removed.

    Returns
    -------
    PassResult
        The number of removed neurons and of parameters before and after.
    """
    result = PassResult(name="dead_neuron_elimination", params_before=graph.total_params)
    for layer, following in zip(graph.layers, graph.layers[1:]):
        if layer.firing_rates is None or layer.neuron_type == LINEAR:
            continue
        keep = ~(layer.firing_rates <= threshold)
        result.neurons_removed += int((~keep).sum())
        _keep_neurons(layer, following, keep)
    result.params_after = graph.total_params
    return result


def layer_fusion(graph: SNNGraph) -> PassResult:
    """Multiply each linear layer into the layer that follows it.

    A layer with ``neuron_type="linear"`` hands on its weighted sum, so ``W2 @ (W1 @ x)`` equals
    ``(W2 @ W1) @ x`` and one layer does the work of both. A layer of spiking neurons is never fused:
    its threshold stands between the two products, also when it does not fire, because a silent layer
    passes nothing on and the product of the weights would. The product is computed and stored in
    double precision, also for integer weights.

    Parameters
    ----------
    graph : SNNGraph
        The network, changed in place.

    Returns
    -------
    PassResult
        The number of fused layers and of parameters before and after.
    """
    result = PassResult(name="layer_fusion", params_before=graph.total_params)
    i = 0
    while i < len(graph.layers) - 1:
        linear, following = graph.layers[i], graph.layers[i + 1]
        if linear.neuron_type != LINEAR:
            i += 1
            continue
        graph.layers[i : i + 2] = [
            LayerNode(
                name=f"{linear.name}+{following.name}",
                n_inputs=linear.n_inputs,
                n_neurons=following.n_neurons,
                weights=_double(following.weights) @ _double(linear.weights),
                neuron_type=following.neuron_type,
                firing_rates=following.firing_rates,
            )
        ]
        result.layers_fused += 1
    result.params_after = graph.total_params
    return result


def redundancy_elimination(graph: SNNGraph, correlation_threshold: float = 0.99) -> PassResult:
    """Merge neurons of a layer whose weights are nearly the same.

    Neurons with equal weights receive the same input and fire together. One of them stays, and the
    next layer adds the outgoing weights of the others to those of the one that stays. The merge is
    exact for equal weights, as long as the neurons draw no noise of their own. For nearly equal ones
    it is an approximation, which takes the mean of their weights. The last layer keeps all neurons.
    After a merge the weights of the layer and of the next one are in double precision, also when
    they were integers.

    Parameters
    ----------
    graph : SNNGraph
        The network, changed in place.
    correlation_threshold : float, default=0.99
        Two neurons are merged when the product of their weight vectors, divided by the larger of the
        two squared lengths, exceeds this value. It is 1 for equal vectors, and vectors that point the
        same way but differ in length give the ratio of the lengths.

    Returns
    -------
    PassResult
        The number of removed neurons and of parameters before and after.
    """
    result = PassResult(name="redundancy_elimination", params_before=graph.total_params)
    for layer, following in zip(graph.layers, graph.layers[1:]):
        weights, outgoing = _double(layer.weights), _double(following.weights)
        products = weights @ weights.T
        squares = np.diag(products)
        larger = np.maximum.outer(squares, squares)
        alike = products > correlation_threshold * larger
        keep = np.ones(layer.n_neurons, dtype=bool)
        for first in range(layer.n_neurons):
            if not keep[first] or squares[first] < 1e-20:
                continue
            group = np.flatnonzero(alike[first] & keep & (np.arange(layer.n_neurons) >= first))
            if len(group) > 1:
                weights[first] += (weights[group] - weights[first]).mean(axis=0)
                outgoing[:, first] = outgoing[:, group].sum(axis=1)
                keep[group[1:]] = False
        if not keep.all():
            result.neurons_removed += int((~keep).sum())
            layer.weights, following.weights = weights, outgoing
            _keep_neurons(layer, following, keep)
    result.params_after = graph.total_params
    return result


def _double(weights: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return a copy of the weights in double precision, or in their own type when that is wider."""
    return weights.astype(np.promote_types(weights.dtype, np.float64))


def _keep_neurons(layer: LayerNode, following: LayerNode, keep: np.ndarray[Any, Any]) -> None:
    """Drop the other neurons of a layer and the inputs that the next layer had from them."""
    layer.weights = layer.weights[keep]
    layer.n_neurons = layer.weights.shape[0]
    if layer.firing_rates is not None:
        layer.firing_rates = layer.firing_rates[keep]
    following.weights = following.weights[:, keep]
    following.n_inputs = following.weights.shape[1]


def optimize(
    graph: SNNGraph,
    passes: list[str] | None = None,
) -> tuple[SNNGraph, OptimizationReport]:
    """Run optimisation passes on a copy of an SNN graph.

    Parameters
    ----------
    graph : SNNGraph
        The network; it stays as it is.
    passes : list[str] | None, default=None
        Names of the passes in the order in which they run: ``"dead_neuron_elimination"``,
        ``"redundancy_elimination"`` and ``"layer_fusion"``. Without a list all three run, in this
        order.

    Returns
    -------
    tuple[SNNGraph, OptimizationReport]
        The optimised network and what each pass did.

    Raises
    ------
    ValueError
        If a pass has another name than these three.
    """
    pass_map = {
        "dead_neuron_elimination": dead_neuron_elimination,
        "redundancy_elimination": redundancy_elimination,
        "layer_fusion": layer_fusion,
    }
    names = list(pass_map) if passes is None else passes
    unknown = [name for name in names if name not in pass_map]
    if unknown:
        raise ValueError(
            f"unknown optimiser pass {unknown[0]!r}; choose from {', '.join(pass_map)}"
        )

    report = OptimizationReport(
        params_before=graph.total_params,
        neurons_before=graph.total_neurons,
    )
    smaller = graph.copy()
    for name in names:
        report.pass_results.append(pass_map[name](smaller))

    report.params_after = smaller.total_params
    report.neurons_after = smaller.total_neurons
    return smaller, report
