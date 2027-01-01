# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Neuron-to-Core Mapping

"""Map network neurons to physical cores on neuromorphic hardware.

Implements greedy, balanced, and locality-aware mapping strategies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .device import DeviceSpec


@dataclass
class NeuronPlacement:
    """Placement of a single neuron on hardware."""

    neuron_id: int
    core_id: int
    local_id: int  # position within the core


def input_axons(
    adjacency: np.ndarray[Any, Any], placements: list[NeuronPlacement]
) -> dict[int, int]:
    """Count the input axons that each core needs.

    Parameters
    ----------
    adjacency : np.ndarray[Any, Any]
        Weights of shape (N, N), a row for each source; every entry other than 0 is a synapse.
    placements : list[NeuronPlacement]
        Core of each neuron. Neurons without a place are not counted as targets.

    Returns
    -------
    dict[int, int]
        For each used core the number of neurons, on any core, with a synapse to it.
    """
    targets: dict[int, list[int]] = {}
    for placement in placements:
        targets.setdefault(placement.core_id, []).append(placement.neuron_id)
    return {
        core: int(np.count_nonzero(np.any(adjacency[:, neurons] != 0, axis=1)))
        for core, neurons in targets.items()
    }


class Mapper:
    """Map neurons to cores using different strategies.

    A strategy fills cores up to their neurons. Whether each core also has enough input axons
    depends on the connections; ``Deployer`` checks it for the finished mapping.
    """

    @staticmethod
    def _dimensions(adjacency: np.ndarray[Any, Any], device: DeviceSpec) -> tuple[int, int]:
        if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
            raise ValueError("adjacency must be a two-dimensional square matrix")
        for name in ("cores", "neurons_per_core"):
            value = getattr(device, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        n = adjacency.shape[0]
        npc = int(device.neurons_per_core)
        if n > int(device.cores) * npc:
            raise ValueError("network exceeds device neuron capacity")
        return n, npc

    def map_greedy(
        self,
        adjacency: np.ndarray[Any, Any],
        device: DeviceSpec,
    ) -> list[NeuronPlacement]:
        """Greedy sequential mapping: fill cores one by one.

        Simple but fast. Good baseline.

        Parameters
        ----------
        adjacency : np.ndarray[Any, Any]
            Two-dimensional square adjacency matrix; an empty square is valid.
        device : DeviceSpec
            Device with positive integer core and per-core neuron capacities.

        Returns
        -------
        list[NeuronPlacement]
            One unique physical slot per neuron, ordered by neuron id.

        Raises
        ------
        ValueError
            If adjacency is not square, a capacity is invalid, or the network
            exceeds the product of the device capacities.
        """
        n, npc = self._dimensions(adjacency, device)
        placements = []

        for i in range(n):
            core = i // npc
            local = i % npc
            placements.append(NeuronPlacement(neuron_id=i, core_id=core, local_id=local))

        return placements

    def map_balanced(
        self,
        adjacency: np.ndarray[Any, Any],
        device: DeviceSpec,
    ) -> list[NeuronPlacement]:
        """Balanced mapping: distribute neurons evenly across cores.

        Neurons are assigned round-robin to minimize load imbalance.

        Parameters
        ----------
        adjacency : np.ndarray[Any, Any]
            Two-dimensional square adjacency matrix; an empty square is valid.
        device : DeviceSpec
            Device with positive integer core and per-core neuron capacities.

        Returns
        -------
        list[NeuronPlacement]
            One unique physical slot per neuron, ordered by neuron id.

        Raises
        ------
        ValueError
            If adjacency is not square, a capacity is invalid, or the network
            exceeds the product of the device capacities.
        """
        n, npc = self._dimensions(adjacency, device)
        n_cores = (n + npc - 1) // npc

        placements = []
        core_counts = [0] * n_cores

        for i in range(n):
            core = i % n_cores
            placements.append(
                NeuronPlacement(
                    neuron_id=i,
                    core_id=core,
                    local_id=core_counts[core],
                )
            )
            core_counts[core] += 1

        return placements

    def map_locality(
        self,
        adjacency: np.ndarray[Any, Any],
        device: DeviceSpec,
    ) -> list[NeuronPlacement]:
        """Locality-aware mapping: cluster connected neurons on same core.

        Uses a simple greedy clustering: start from the most connected
        neuron, pack its neighbours into the same core until full. Degree and
        connection-strength ties retain ascending neuron order.

        Parameters
        ----------
        adjacency : np.ndarray[Any, Any]
            Two-dimensional square adjacency matrix; an empty square is valid.
        device : DeviceSpec
            Device with positive integer core and per-core neuron capacities.

        Returns
        -------
        list[NeuronPlacement]
            One unique physical slot per neuron, ordered by neuron id.

        Raises
        ------
        ValueError
            If adjacency is not square, a capacity is invalid, or the network
            exceeds the product of the device capacities.
        """
        n, npc = self._dimensions(adjacency, device)
        placed: set[int] = set()
        placements_dict: dict[int, NeuronPlacement] = {}

        # Degree-ordered seed selection
        degree = np.abs(adjacency).sum(axis=1) + np.abs(adjacency).sum(axis=0)
        order = np.argsort(-degree, kind="stable")  # highest degree first

        current_core = 0
        current_local = 0

        for seed in order:
            if seed in placed:
                continue

            # Start new core with seed
            if current_local >= npc:
                current_core += 1
                current_local = 0

            placements_dict[seed] = NeuronPlacement(
                neuron_id=int(seed), core_id=current_core, local_id=current_local
            )
            placed.add(int(seed))
            current_local += 1

            # Pack neighbors of seed into same core
            neighbors = np.nonzero(adjacency[seed])[0]
            neighbor_strength = np.abs(adjacency[seed, neighbors])
            sorted_neighbors = neighbors[np.argsort(-neighbor_strength, kind="stable")]

            for nb in sorted_neighbors:
                nb = int(nb)
                if nb in placed or current_local >= npc:
                    continue
                placements_dict[nb] = NeuronPlacement(
                    neuron_id=nb, core_id=current_core, local_id=current_local
                )
                placed.add(nb)
                current_local += 1

        return [placements_dict[i] for i in range(n)]
