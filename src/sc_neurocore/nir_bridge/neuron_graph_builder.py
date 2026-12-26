# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SCNetwork to hardware neuron graph conversion

"""Build the hardware-targeted neuron graph from a parsed SCNetwork."""

from __future__ import annotations

import logging
from typing import Any

from sc_neurocore.nir_bridge.neuron_graph_connections import SignalWalk, lower_connections
from sc_neurocore.nir_bridge.neuron_graph_contracts import NeuronGraph, NeuronSpec
from sc_neurocore.nir_bridge.neuron_graph_dense import DenseRoom
from sc_neurocore.nir_bridge.neuron_graph_hierarchy import _inline_single_port_subgraphs
from sc_neurocore.nir_bridge.neuron_graph_nodes import (
    _SC_NODE_TO_TYPE,
    _extract_neuron_params,
)
from .refusals import NirRefusal

logger = logging.getLogger("sc_neurocore.nir_bridge.neuron_graph")


def from_scnetwork(
    network: Any, dt: float | None = None, *, max_synapses: int | None = None
) -> NeuronGraph:
    """Convert a parsed SCNetwork to the FPGA-targeted neuron graph.

    Parameters
    ----------
    network : SCNetwork
        Parsed SC-NeuroCore network returned by :func:`from_nir`.
    dt : float or None, optional
        Simulation timestep override. When omitted, each neuron node retains
        its imported timestep and the first population supplies the graph
        timestep.
    max_synapses : int or None, optional
        Most weights that the convolutions and poolings may become together, most that
        the nodes behind them may compute together, and most that the connections may
        hold together. When omitted, the memory of the host is the limit. Pass
        ``fpga_compiler.MAX_SYNTHESISABLE_SYNAPSES`` for a network that is going to be
        compiled.

    Returns
    -------
    NeuronGraph
        Ordered populations, lowered weighted connections, graph boundaries,
        and preserved nested hierarchy metadata.

    Raises
    ------
    NirRefusal
        If nested graph boundaries are ambiguous, pass-through metadata cannot
        be represented exactly, no neuron population remains after lowering, or
        the graph or its connections need more weights than the limit.
    """
    network.topo_order
    (
        nodes,
        edges,
        topo_order,
        boundary_inputs,
        boundary_outputs,
        recurrent_map,
        hierarchy,
    ) = _inline_single_port_subgraphs(network)

    populations: list[NeuronSpec] = []
    input_pop = ""
    output_pop = ""
    for name in topo_order:
        node = nodes[name]
        class_name = type(node).__name__
        if class_name in {"SCLIFNode", "SCIFNode", "SCCubaLIFNode"} and node.reset_mode != "reset":
            raise NirRefusal(
                f"Hardware lowering cannot preserve subtract reset at {name!r}; "
                "the current neuron templates reset to v_reset"
            )
        if class_name == "SCInputNode":
            if name in boundary_inputs or not input_pop:
                input_pop = name
            continue
        if class_name == "SCOutputNode":
            if name in boundary_outputs or not output_pop:
                output_pop = name
            continue
        neuron_type = _SC_NODE_TO_TYPE.get(class_name)
        if neuron_type is None:
            continue

        n_neurons = getattr(node, "n_neurons", 1)
        node_dt = dt if dt is not None else getattr(node, "dt", 1.0)
        populations.append(
            NeuronSpec(
                name=name,
                neuron_type=neuron_type,
                n_neurons=max(1, n_neurons),
                params=_extract_neuron_params(node, neuron_type),
                dt=node_dt,
            )
        )

    if not input_pop and populations:
        input_pop = populations[0].name
    if not output_pop and populations:
        output_pop = populations[-1].name
    if not populations:
        raise NirRefusal(
            "NeuronGraph requires at least one neuron population. "
            "The NIR graph may contain only pass-through nodes."
        )

    walk = SignalWalk(nodes, edges, topo_order, recurrent_map, DenseRoom(max_synapses))
    connections = lower_connections(walk, populations, boundary_outputs)
    global_dt = dt if dt is not None else populations[0].dt
    graph = NeuronGraph(
        populations=populations,
        connections=connections,
        input_pop=input_pop,
        output_pop=output_pop,
        dt=global_dt,
        hierarchy=hierarchy,
        timing="simulated",
    )
    logger.info(
        "Built NeuronGraph: %d populations, %d connections, %d neurons, %d synapses",
        len(populations),
        len(connections),
        graph.total_neurons,
        graph.total_synapses,
    )
    return graph
