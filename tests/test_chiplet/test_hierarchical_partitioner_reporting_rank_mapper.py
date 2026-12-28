# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestRankMapper from former test_hierarchical_partitioner_reporting.py

"""Focused suite: TestRankMapper from former test_hierarchical_partitioner_reporting.py."""

from __future__ import annotations

from collections import Counter

import pytest

from sc_neurocore.chiplet import (
    HierarchyLevel,
    RankMapper,
)
from tests.test_chiplet.hierarchical_partitioner_support import (
    make_chain_graph as _make_chain_graph,
)


class TestRankMapper:
    """Mapping partitions onto ranks and hierarchy levels."""

    def test_basic_assignment(self) -> None:
        """Four partitions map onto two ranks, each within range."""
        mapper = RankMapper(num_ranks=2)
        parts = [[0, 1], [2, 3], [4, 5], [6, 7]]
        mapping = mapper.assign(parts)
        assert len(mapping) == 4
        assert all(0 <= v < 2 for v in mapping.values())

    def test_fewer_partitions_than_ranks(self) -> None:
        """With more ranks than partitions, each partition gets its own rank."""
        mapper = RankMapper(num_ranks=8)
        parts = [[0, 1], [2, 3]]
        mapping = mapper.assign(parts)
        assert mapping[0] == 0
        assert mapping[1] == 1

    def test_cross_rank_edges(self) -> None:
        """A chain split across two ranks has a cross-rank edge."""
        g = _make_chain_graph(6)
        parts = [[0, 1, 2], [3, 4, 5]]
        mapper = RankMapper(num_ranks=2)
        cross = mapper.cross_rank_edges(g, parts)
        assert cross >= 1

    def test_hierarchy_levels(self) -> None:
        """The mapper keeps the hierarchy levels it was given."""
        mapper = RankMapper(num_ranks=4, hierarchy=[HierarchyLevel.RACK, HierarchyLevel.NODE])
        assert mapper.hierarchy[0] == HierarchyLevel.RACK

    @pytest.mark.parametrize("ranks", [1, 2, 3, 4, 7])
    def test_no_rank_has_two_partitions_more_than_another(self, ranks: int) -> None:
        """Every count of partitions is spread evenly, in order, over all ranks."""
        mapper = RankMapper(num_ranks=ranks)
        for count in range(ranks, 4 * ranks + 1):
            mapping = mapper.assign([[vertex] for vertex in range(count)])
            assert list(mapping) == list(range(count))
            order = list(mapping.values())
            assert order == sorted(order)
            loads = Counter(order)
            assert set(loads) == set(range(ranks))
            assert max(loads.values()) - min(loads.values()) <= 1

    def test_an_exact_multiple_keeps_equal_neighbouring_blocks(self) -> None:
        """Eight partitions on four ranks stay in pairs of neighbours."""
        mapping = RankMapper(num_ranks=4).assign([[vertex] for vertex in range(8)])
        assert list(mapping.values()) == [0, 0, 1, 1, 2, 2, 3, 3]

    @pytest.mark.parametrize("ranks", [0, -2])
    def test_a_mapper_without_a_rank_is_refused(self, ranks: int) -> None:
        """Fewer than one rank is named when the mapper is made."""
        with pytest.raises(ValueError, match=f"num_ranks must be at least 1, got {ranks}"):
            RankMapper(num_ranks=ranks)
