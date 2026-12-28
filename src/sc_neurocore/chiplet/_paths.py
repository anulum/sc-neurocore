# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lowest-latency paths between the dies of a package

"""Find the lowest-latency paths between dies and the next die on each of them.

The generated dies and the traffic estimate read the same table of next dies, so the estimate
charges the links that an event takes in the circuit.
"""

from __future__ import annotations

from collections import defaultdict, deque
from fractions import Fraction

from sc_neurocore.chiplet.topology import ChipletTopology, InterposerLink


def lowest_latency_paths(
    topology: ChipletTopology, src_die: int
) -> dict[int, list[InterposerLink]]:
    """Return the links of the lowest-latency path to every die that ``src_die`` reaches.

    Of several paths with the lowest latency it is one with the fewest links. The latencies are
    compared as exact sums, because the order must hold after rounding too.

    Parameters
    ----------
    topology : ChipletTopology
        Directed die and interposer link graph.
    src_die : int
        Die on which the paths begin.

    Returns
    -------
    dict[int, list[InterposerLink]]
        Links of the path to each reached die; none for ``src_die`` itself.
    """
    outgoing: defaultdict[int, list[tuple[InterposerLink, Fraction]]] = defaultdict(list)
    for link in topology.links:
        outgoing[link.src_die].append((link, Fraction(link.latency_ns)))
    paths: dict[int, list[InterposerLink]] = {src_die: []}
    cost = {src_die: (Fraction(0), 0)}
    queue: deque[int] = deque([src_die])
    while queue:
        current = queue.popleft()
        latency, hops = cost[current]
        for link, added in outgoing[current]:
            candidate = (latency + added, hops + 1)
            if link.dst_die not in cost or candidate < cost[link.dst_die]:
                cost[link.dst_die] = candidate
                paths[link.dst_die] = [*paths[current], link]
                queue.append(link.dst_die)
    return paths


def next_dies(topology: ChipletTopology) -> dict[int, dict[int, int]]:
    """Return for every die the die to which it sends an event for each destination.

    With every step the rest of the way has a lower latency, or the same latency and one link
    less. An event therefore never returns to a die that it has left.

    Parameters
    ----------
    topology : ChipletTopology
        Directed die and interposer link graph.

    Returns
    -------
    dict[int, dict[int, int]]
        Next die by the die that sends and the destination; a destination that cannot be
        reached is missing.
    """
    senders = {die.die_id for die in topology.dies} | {link.src_die for link in topology.links}
    return {
        die_id: {
            destination: path[0].dst_die
            for destination, path in lowest_latency_paths(topology, die_id).items()
            if path
        }
        for die_id in senders
    }
