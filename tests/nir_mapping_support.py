# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — networks for the tests of the mapping reports

"""Real NIR graphs whose nodes, neurons and synapses can be counted by hand."""

from __future__ import annotations

import nir
import numpy as np


def leaky(*shape: int) -> nir.LIF:
    """Return leaky neurons in the given arrangement."""
    ones = np.ones(shape)
    return nir.LIF(tau=ones, r=ones, v_leak=0 * ones, v_threshold=ones, v_reset=0 * ones)


def chain(
    shape_in: tuple[int, ...], shape_out: tuple[int, ...], **nodes: nir.NIRNode
) -> nir.NIRGraph:
    """Return input, the given nodes in their order and output."""
    named = {
        "input": nir.Input({"input": np.array(shape_in)}),
        **nodes,
        "output": nir.Output({"output": np.array(shape_out)}),
    }
    names = list(named)
    return nir.NIRGraph(nodes=named, edges=list(zip(names, names[1:])))


def dense_graph() -> nir.NIRGraph:
    """Return four inputs into eight leaky neurons through 32 weights."""
    return chain((4,), (8,), dense=nir.Linear(np.ones((8, 4))), lif=leaky(8))
