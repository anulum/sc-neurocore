# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the number of parts that the hierarchical partitioner returns

"""A caller gets as many parts as it asked for, each with a vertex and a seed."""

from __future__ import annotations

import pytest

from sc_neurocore.chiplet import CorrelationAwareGraph, HierarchicalPartitioner
from tests.test_chiplet.hierarchical_partitioner_support import build_graph, make_chain_graph


@pytest.mark.parametrize("graph", [build_graph(60), make_chain_graph(60)], ids=["random", "chain"])
@pytest.mark.parametrize("threshold", [0, 10, 50, 100])
def test_every_requested_part_is_returned(graph: CorrelationAwareGraph, threshold: int) -> None:
    """Merging vertices before a cut never leaves fewer of them than parts are still to be made."""
    for requested in range(1, 61):
        partitioner = HierarchicalPartitioner(
            num_partitions=requested,
            coarsen_threshold=threshold,
            kl_iterations=1,
            refine_backend="python",
        )
        parts, seeds = partitioner.partition(graph)
        assert (len(parts), len(seeds)) == (requested, requested)
        assert all(parts)
        assert sorted(vertex for part in parts for vertex in part) == list(range(60))
