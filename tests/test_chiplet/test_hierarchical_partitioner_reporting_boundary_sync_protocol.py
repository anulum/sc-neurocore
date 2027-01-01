# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestBoundarySyncProtocol from former test_hierarchical_partitioner_reporting.py

"""Focused suite: TestBoundarySyncProtocol from former test_hierarchical_partitioner_reporting.py."""

from __future__ import annotations

import numpy as np
import pytest

from sc_neurocore.chiplet import (
    BoundarySyncConfig,
    BoundarySyncProtocol,
    CorrelationAwareGraph,
    CorrelationEdge,
)
from tests.test_chiplet.hierarchical_partitioner_support import (
    make_chain_graph as _make_chain_graph,
)


class TestBoundarySyncProtocol:
    """Boundary buffers and the SCC budget of the sync protocol."""

    def test_init_buffers(self) -> None:
        """Initialising buffers for a bisected chain creates at least one."""
        g = _make_chain_graph(6, scc=0.2)
        parts = [[0, 1, 2], [3, 4, 5]]
        seeds = [0xACE1, 0xBEEF]
        sync = BoundarySyncProtocol()
        count = sync.init_buffers(g, parts, seeds)
        assert count >= 1
        assert sync.num_buffers == count

    def test_scc_budget_no_violations(self) -> None:
        """Boundary SCC under the budget reports no violation."""
        g = _make_chain_graph(6, scc=0.05)
        parts = [[0, 1, 2], [3, 4, 5]]
        sync = BoundarySyncProtocol(BoundarySyncConfig(max_boundary_scc_budget=0.1))
        violations = sync.check_scc_budget(g, parts)
        assert violations == []

    def test_scc_budget_with_violations(self) -> None:
        """Boundary SCC over the budget reports a violation."""
        g = _make_chain_graph(6, scc=0.5)
        parts = [[0, 1, 2], [3, 4, 5]]
        sync = BoundarySyncProtocol(BoundarySyncConfig(max_boundary_scc_budget=0.1))
        violations = sync.check_scc_budget(g, parts)
        assert len(violations) >= 1

    def test_buffer_seed_nonzero(self) -> None:
        """Equal partition seeds still give boundary buffers a nonzero seed."""
        g = _make_chain_graph(4, scc=0.1)
        parts = [[0, 1], [2, 3]]
        seeds = [0x0001, 0x0001]  # same seed → XOR = 0 → forced to 1
        sync = BoundarySyncProtocol()
        sync.init_buffers(g, parts, seeds)
        for seed in sync.boundary_buffers.values():
            assert seed != 0

    def test_a_new_partition_replaces_the_buffers_of_the_former_one(self) -> None:
        """Edges that no longer cross a boundary lose their buffer."""
        g = _make_chain_graph(6)
        sync = BoundarySyncProtocol()
        assert sync.init_buffers(g, [[0, 1], [2, 3], [4, 5]], [3, 5, 9]) == 2
        assert set(sync.boundary_buffers) == {(1, 2), (3, 4)}

        count = sync.init_buffers(g, [[0, 1, 2], [3, 4, 5]], [3, 5])

        assert count == sync.num_buffers == 1
        assert sync.boundary_buffers == {(2, 3): 3 ^ 5}

    def test_a_partition_without_a_boundary_leaves_no_buffer(self) -> None:
        """One single part has no boundary, so nothing of the former parts stays."""
        g = _make_chain_graph(4)
        sync = BoundarySyncProtocol()
        assert sync.init_buffers(g, [[0, 1], [2, 3]], [3, 5]) == 1

        assert sync.init_buffers(g, [[0, 1, 2, 3]], [3]) == 0

        assert sync.num_buffers == 0

    def test_a_pair_that_is_listed_twice_shares_one_buffer(self) -> None:
        """Both listed edges are counted, and the pair has one seed."""
        g = CorrelationAwareGraph(2, [CorrelationEdge(0, 1), CorrelationEdge(0, 1)])
        sync = BoundarySyncProtocol()

        assert sync.init_buffers(g, [[0], [1]], [3, 5]) == 2

        assert sync.boundary_buffers == {(0, 1): 3 ^ 5}


def _chain(**settings: int) -> BoundarySyncProtocol:
    """Return the protocol of a chain of six vertices in three parts: two boundary edges."""
    sync = BoundarySyncProtocol(BoundarySyncConfig(**settings))
    sync.init_buffers(_make_chain_graph(6), [[0, 1], [2, 3], [4, 5]], [3, 5, 9])
    return sync


STREAMS = {
    (1, 2): np.repeat([1, 0], 64).astype(np.uint8),
    (3, 4): np.tile([1, 1, 0, 0], 32).astype(np.uint8),
    (0, 1): np.ones(128, dtype=np.uint8),
}


class TestBoundaryExchange:
    """What a partition receives, and when."""

    @pytest.mark.parametrize("bits", [1, 8, 32])
    def test_bits_move_only_within_one_buffer(self, bits: int) -> None:
        """Each piece of the length of the buffer keeps its ones; a longer one moves more."""
        received = _chain(decorrelation_buffer_bits=bits).exchange(0, STREAMS)
        assert set(received) == {(1, 2), (3, 4)}
        for edge, stream in received.items():
            pieces = stream.reshape(-1, bits).sum(axis=1)
            assert pieces.tolist() == STREAMS[edge].reshape(-1, bits).sum(axis=1).tolist()
        moved = received[(3, 4)].tolist() != STREAMS[(3, 4)].tolist()
        assert moved is (bits > 1)

    def test_between_two_exchanges_the_last_streams_stay(self) -> None:
        """With an interval of 3 only the timesteps 0 and 3 read what is sent."""
        sync = _chain(decorrelation_buffer_bits=1, sync_interval_timesteps=3)
        sent = [{edge: np.full(4, step) for edge in STREAMS} for step in range(5)]
        received = [sync.exchange(step, sent[step])[(1, 2)][0] for step in range(5)]
        assert received == [0, 0, 0, 3, 3]

    def test_the_first_exchange_reads_at_any_timestep(self) -> None:
        """A run that starts later has nothing older to go on with, before and after a new partition."""
        sync = _chain(sync_interval_timesteps=4)
        for _ in range(2):
            assert sync.exchange(2, STREAMS)[(1, 2)].sum() == 64
            sync.init_buffers(_make_chain_graph(6), [[0, 1], [2, 3], [4, 5]], [3, 5, 9])

    def test_the_same_seeds_give_the_same_streams(self) -> None:
        """Two protocols agree, and the two edges of one do not share their order."""
        first, second = (_chain().exchange(0, STREAMS) for _ in range(2))
        assert all(np.array_equal(first[edge], second[edge]) for edge in first)
        same = dict.fromkeys(STREAMS, STREAMS[(3, 4)])
        received = _chain().exchange(0, same)
        assert received[(1, 2)].tolist() != received[(3, 4)].tolist()

    def test_an_edge_without_a_stream_is_named(self) -> None:
        """A missing stream and one with two dimensions are refused, and so is a negative time."""
        with pytest.raises(ValueError, match=r"boundary edges \[\(3, 4\)\]"):
            _chain().exchange(0, {(1, 2): STREAMS[(1, 2)]})
        with pytest.raises(ValueError, match=r"boundary edges \[\(1, 2\)\]"):
            _chain().exchange(0, STREAMS | {(1, 2): np.ones((2, 2))})
        with pytest.raises(ValueError, match="timestep must not be negative"):
            _chain().exchange(-1, STREAMS)

    @pytest.mark.parametrize("name", ["decorrelation_buffer_bits", "sync_interval_timesteps"])
    def test_a_setting_below_one_is_refused(self, name: str) -> None:
        """There is neither a buffer without a bit nor an interval without a timestep."""
        with pytest.raises(ValueError, match=f"{name} must be at least 1, got 0"):
            BoundarySyncConfig(**{name: 0})
