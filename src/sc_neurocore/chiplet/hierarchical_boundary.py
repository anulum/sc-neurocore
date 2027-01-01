# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hierarchical partition boundaries

"""Ghost-cell construction and SCC-budgeted boundary synchronisation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from sc_neurocore.chiplet.hierarchical_graph import CorrelationAwareGraph
from sc_neurocore.chiplet.hierarchical_metrics import _build_part_map
from sc_neurocore.utils.decorrelators import ShufflingDecorrelator


class GhostCellManager:
    """Compute read-only halo vertices required by each partition."""

    @staticmethod
    def compute_halos(
        graph: CorrelationAwareGraph,
        partitions: list[list[int]],
    ) -> dict[int, set[int]]:
        """Return the external neighbour vertices required by each partition."""
        part_map = _build_part_map(partitions)
        adjacency = graph.adjacency()
        halos: dict[int, set[int]] = {index: set() for index in range(len(partitions))}
        for partition_index, partition in enumerate(partitions):
            for vertex in partition:
                for neighbour in adjacency.get(vertex, []):
                    if part_map.get(neighbour, partition_index) != partition_index:
                        halos[partition_index].add(neighbour)
        return halos

    @staticmethod
    def halo_sizes(
        graph: CorrelationAwareGraph,
        partitions: list[list[int]],
    ) -> dict[int, int]:
        """Return each partition's ghost-cell count."""
        return {
            partition_index: len(ghosts)
            for partition_index, ghosts in GhostCellManager.compute_halos(
                graph,
                partitions,
            ).items()
        }


@dataclass
class BoundarySyncConfig:
    """Configuration for decorrelated boundary synchronisation.

    Attributes
    ----------
    decorrelation_buffer_bits : int, default=32
        Bits that the buffer of one boundary edge holds. A stream is put in a random order
        within pieces of this length, so a longer buffer removes correlation over a longer time.
    sync_interval_timesteps : int, default=1
        Timesteps from one exchange to the next. Between two exchanges a partition goes on
        with the streams that it received last.
    max_boundary_scc_budget : float, default=0.1
        Largest absolute correlation that a boundary edge may have.
    """

    decorrelation_buffer_bits: int = 32
    sync_interval_timesteps: int = 1
    max_boundary_scc_budget: float = 0.1

    def __post_init__(self) -> None:
        """Refuse a buffer without a bit and an interval without a timestep."""
        for name in ("decorrelation_buffer_bits", "sync_interval_timesteps"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")


class BoundarySyncProtocol:
    """Manage decorrelation seeds and SCC-budget violations at boundaries."""

    def __init__(self, config: BoundarySyncConfig | None = None):
        """Initialise empty buffers and violation state."""
        self.config = config or BoundarySyncConfig()
        self.boundary_buffers: dict[tuple[int, int], int] = {}
        self.violations: list[tuple[int, int, float]] = []
        self._decorrelators: dict[tuple[int, int], ShufflingDecorrelator] = {}
        self._received: dict[tuple[int, int], np.ndarray[Any, Any]] = {}

    def init_buffers(
        self,
        graph: CorrelationAwareGraph,
        partitions: list[list[int]],
        seeds: list[int],
    ) -> int:
        """Initialise a non-zero XOR-derived seed for every boundary edge.

        The buffers of a former partition are replaced. Returns the number of
        boundary edges; a pair that is listed twice shares one buffer.
        """
        part_map = _build_part_map(partitions)
        buffers: dict[tuple[int, int], int] = {}
        count = 0
        for edge in graph.edges:
            source = part_map.get(edge.u, -1)
            target = part_map.get(edge.v, -1)
            if source != target and source >= 0 and target >= 0:
                seed = (seeds[source] ^ seeds[target]) & 0xFFFF
                buffers[(edge.u, edge.v)] = seed or 1
                count += 1
        self.boundary_buffers = buffers
        self._decorrelators = {
            edge: ShufflingDecorrelator(self.config.decorrelation_buffer_bits, seed)
            for edge, seed in buffers.items()
        }
        self._received = {}
        return count

    def exchange(
        self, timestep: int, streams: Mapping[tuple[int, int], np.ndarray[Any, Any]]
    ) -> dict[tuple[int, int], np.ndarray[Any, Any]]:
        """Pass the bitstream of every boundary edge to the partition that reads it.

        At the first call and at each multiple of ``sync_interval_timesteps`` the streams are
        read and their bits put in a random order within the buffer of the edge. The number of
        ones stays. At the other timesteps the last received streams are returned again.

        Parameters
        ----------
        timestep : int
            Number of the timestep, from 0.
        streams : Mapping[tuple[int, int], np.ndarray[Any, Any]]
            One-dimensional bitstream for each boundary edge. Other edges are not read.

        Returns
        -------
        dict[tuple[int, int], np.ndarray[Any, Any]]
            The stream that the reading partition has for each boundary edge.

        Raises
        ------
        ValueError
            The timestep is negative, or a boundary edge has no one-dimensional stream.
        """
        if timestep < 0:
            raise ValueError(f"timestep must not be negative, got {timestep}")
        if not self._received or timestep % self.config.sync_interval_timesteps == 0:
            sent = {edge: np.asarray(streams.get(edge, 0)) for edge in self._decorrelators}
            missing = [edge for edge, stream in sent.items() if stream.ndim != 1]
            if missing:
                raise ValueError(f"no one-dimensional stream for the boundary edges {missing}")
            self._received = {
                edge: self._decorrelators[edge].process(stream) for edge, stream in sent.items()
            }
        return dict(self._received)

    def check_scc_budget(
        self,
        graph: CorrelationAwareGraph,
        partitions: list[list[int]],
    ) -> list[tuple[int, int, float]]:
        """Return boundary edges whose absolute SCC exceeds the budget."""
        part_map = _build_part_map(partitions)
        budget = self.config.max_boundary_scc_budget
        self.violations = [
            (edge.u, edge.v, edge.scc_weight)
            for edge in graph.edges
            if part_map.get(edge.u, -1) != part_map.get(edge.v, -1)
            and abs(edge.scc_weight) > budget
        ]
        return self.violations

    @property
    def num_buffers(self) -> int:
        """Return the number of initialised decorrelation buffers."""
        return len(self.boundary_buffers)


__all__ = ["BoundarySyncConfig", "BoundarySyncProtocol", "GhostCellManager"]
