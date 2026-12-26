# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — a refused graph is told apart from a fault of the bridge

"""Refuse graphs in every stage of the bridge with the class that marks authored texts."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from sc_neurocore.nir_bridge import compile_network_to_fpga, from_nir, from_scnetwork
from sc_neurocore.nir_bridge.execution_metadata import EXECUTION_METADATA_KEY
from sc_neurocore.nir_bridge.graph_identity import GRAPH_ORDER_KEY
from sc_neurocore.nir_bridge.node_map import map_node
from sc_neurocore.nir_bridge.refusals import NirRefusal, UnsupportedNirNode
from sc_neurocore.refusals import AuthoredRefusal


def _chain(*nodes: Any, width: int = 2, metadata: dict[str, Any] | None = None) -> Any:
    """Return a graph whose nodes ``n0``, ``n1`` … follow one another."""
    names = [f"n{index}" for index in range(len(nodes))]
    path = ["input", *names, "output"]
    return nir.NIRGraph(
        nodes={
            "input": nir.Input(np.array([width])),
            **dict(zip(names, nodes, strict=True)),
            "output": nir.Output(np.array([width])),
        },
        edges=list(zip(path, path[1:], strict=False)),
        metadata=metadata or {},
        type_check=False,
    )


def _neurons(width: int = 2) -> Any:
    """Return leaky neurons that every stage accepts."""
    ones = np.ones(width)
    return nir.LIF(tau=5 * ones, r=ones, v_leak=0 * ones, v_threshold=ones, v_reset=0 * ones)


def _compiled(graph: Any, **options: Any) -> Any:
    """Take a graph through the import, the lowering and the circuit."""
    return compile_network_to_fpga(from_scnetwork(from_nir(graph)), **options)


_REFUSED = {
    "execution settings": (
        _chain(_neurons(), metadata={EXECUTION_METADATA_KEY: "{"}),
        {},
        "NIR execution metadata is not readable JSON",
    ),
    "recorded order": (
        _chain(_neurons(), metadata={GRAPH_ORDER_KEY: "[]"}),
        {},
        "Invalid NIR graph order metadata: order fields differ",
    ),
    "unreadable order": (
        _chain(_neurons(), metadata={GRAPH_ORDER_KEY: "{"}),
        {},
        "Invalid NIR graph order metadata: order is not readable JSON",
    ),
    "node parameters": (
        _chain(nir.Conv1d(None, np.ones((1, 1, 2)), 1, "same", 1, 1, np.zeros(1)), _neurons()),
        {},
        "Conv 'same' padding needs an even effective kernel span (dilation * (kernel - 1)); "
        "use explicit integer padding for this kernel/dilation",
    ),
    "convolution": (
        _chain(nir.Conv1d(None, np.ones((1, 1, 2)), 1, 0, 1, 1, np.zeros(1)), _neurons()),
        {},
        "Conv1d node 'n0' requires input_shape for FPGA lowering",
    ),
    "populations": (
        _chain(nir.Linear(np.eye(2))),
        {},
        "NeuronGraph requires at least one neuron population. "
        "The NIR graph may contain only pass-through nodes.",
    ),
    "word width": (
        _chain(nir.Linear(np.eye(2)), _neurons()),
        {"data_width": 0, "fraction": 0},
        "data_width 0 is outside the synthesisable range [1, 64]",
    ),
}


@pytest.mark.parametrize("stage", _REFUSED)
def test_a_refused_graph_names_its_fault_in_an_authored_text(stage: str) -> None:
    """A caller may show the text of this class; it holds nothing that Python generated."""
    graph, options, text = _REFUSED[stage]

    with pytest.raises(AuthoredRefusal) as refused:
        _compiled(graph, **options)

    assert (type(refused.value), str(refused.value)) == (NirRefusal, text)


def test_an_unknown_node_type_is_a_refusal_and_an_unimplemented_one() -> None:
    """Both kinds of handler keep working for a node that has no model."""
    nested = _chain(_neurons())

    with pytest.raises(NirRefusal, match=r"^NIR node type NIRGraph .* \(node: 'n0'\)$") as refused:
        map_node("n0", nested)

    assert type(refused.value) is UnsupportedNirNode
    assert isinstance(refused.value, NotImplementedError)


def test_an_unreadable_file_is_no_authored_text(tmp_path: Path) -> None:
    """Its message holds the path of the file, which a service must not repeat."""
    path = tmp_path / "network.nir"
    path.write_bytes(b"no HDF5 document")

    with pytest.raises(ValueError, match="Failed to read NIR file") as failed:
        from_nir(path)
    assert not isinstance(failed.value, AuthoredRefusal)
