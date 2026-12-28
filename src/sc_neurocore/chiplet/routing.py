# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Chiplet routing and package-link analysis

"""AER routing tables, path selection, timing, congestion, and link energy."""

from __future__ import annotations

import math
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from sc_neurocore.chiplet._paths import lowest_latency_paths, next_dies
from sc_neurocore.chiplet.topology import ChipletTopology, InterposerLink, InterposerTech


@dataclass
class RoutingEntry:
    """Map one source neuron to a remote die, neuron, and Q8.8 weight."""

    src_neuron: int
    dst_die: int
    dst_neuron: int
    weight_q88: int = 256


@dataclass
class RoutingTable:
    """Store AER routes originating on one die."""

    die_id: int
    entries: list[RoutingEntry] = field(default_factory=list)

    def add_route(self, src: int, dst_die: int, dst_neuron: int, weight: int = 256) -> None:
        """Append one source-to-destination route."""
        self.entries.append(RoutingEntry(src, dst_die, dst_neuron, weight))

    def routes_to_die(self, target_die: int) -> list[RoutingEntry]:
        """Return entries whose destination is ``target_die``."""
        return [entry for entry in self.entries if entry.dst_die == target_die]

    @property
    def num_entries(self) -> int:
        """Return the number of routes in the table."""
        return len(self.entries)

    @property
    def target_dies(self) -> list[int]:
        """Return sorted unique destination die identifiers."""
        return sorted({entry.dst_die for entry in self.entries})


def compute_decorrelation_seeds(topology: ChipletTopology) -> dict[tuple[int, int], int]:
    """Assign deterministic non-zero LFSR seeds to directed links.

    The golden-ratio sequence spreads adjacent link indices over the 16-bit
    state space while preserving reproducibility. Two links that join the same dies in the
    same direction are refused with ``ValueError``.
    """
    topology.require_distinct_links()
    phi_inverse = 0.6180339887498949
    return {
        (link.src_die, link.dst_die): int((index * phi_inverse * 65535) % 65535) + 1
        for index, link in enumerate(topology.links)
    }


_ENERGY_PJ_PER_BIT: dict[InterposerTech, float] = {
    InterposerTech.UCIE: 0.5,
    InterposerTech.BOW: 0.3,
    InterposerTech.EMIB: 0.2,
    InterposerTech.COWOS: 0.1,
    InterposerTech.ORGANIC: 2.0,
    InterposerTech.CUSTOM: 0.5,
}


def link_energy_pj(link: InterposerLink, bits: int) -> float:
    """Return energy in picojoules for ``bits`` transmitted over ``link``."""
    if bits < 0:
        raise ValueError("bits must be >= 0")
    return _ENERGY_PJ_PER_BIT[link.technology] * bits


@dataclass
class PackageEnergyReport:
    """Record per-link and aggregate communication energy."""

    per_link_pj: dict[tuple[int, int], float] = field(default_factory=dict)
    total_pj: float = 0.0

    @property
    def total_nj(self) -> float:
        """Return aggregate energy in nanojoules."""
        return self.total_pj / 1000.0


def estimate_package_energy(
    topology: ChipletTopology,
    bits_per_link: int = 256,
) -> PackageEnergyReport:
    """Estimate communication energy for uniform traffic on every link.

    A link to a die that the topology does not list yet counts like every other.

    Parameters
    ----------
    topology : ChipletTopology
        Directed die and interposer link graph.
    bits_per_link : int, default=256
        Bits that every directed link carries.

    Returns
    -------
    PackageEnergyReport
        Energy of each directed link and their sum.

    Raises
    ------
    ValueError
        If ``bits_per_link`` is negative or two links join the same dies in the same direction.
    """
    if bits_per_link < 0:
        raise ValueError("bits_per_link must be >= 0")
    topology.require_distinct_links()
    report = PackageEnergyReport()
    for link in topology.links:
        key = (link.src_die, link.dst_die)
        energy = link_energy_pj(link, bits_per_link)
        report.per_link_pj[key] = energy
        report.total_pj += energy
    return report


@dataclass
class CongestionReport:
    """Record per-link utilisation and the highest-utilisation link."""

    utilisation: dict[tuple[int, int], float] = field(default_factory=dict)
    bottleneck: tuple[int, int] | None = None
    max_utilisation: float = 0.0


def estimate_congestion(
    topology: ChipletTopology,
    routing_tables: dict[int, RoutingTable],
    events_per_cycle: int = 100,
) -> CongestionReport:
    """Estimate how much of each link's bandwidth the routed events ask for.

    Every entry of a table offers ``events_per_cycle`` events in each clock cycle of its source
    die. An event loads all links that it passes in the generated package, where each die
    sends it to the next die of its own lowest-latency path, and an event for its own die
    loads none. The ratio is offered traffic: above 1 the link cannot carry it.

    Parameters
    ----------
    topology : ChipletTopology
        Directed die and interposer link graph.
    routing_tables : dict[int, RoutingTable]
        Routing table of each source die, by die identifier.
    events_per_cycle : int, default=100
        Events that each entry offers per clock cycle of its source die.

    Returns
    -------
    CongestionReport
        Offered traffic over bandwidth for every directed link, and the most loaded link.

    Raises
    ------
    ValueError
        If ``events_per_cycle`` is negative, two links join the same dies in the same
        direction, a table belongs to another die or to none of the topology, or no path
        leads to a destination.
    """
    if events_per_cycle < 0:
        raise ValueError("events_per_cycle must be >= 0")
    topology.require_distinct_links()
    following = next_dies(topology)
    events_per_second: defaultdict[tuple[int, int], float] = defaultdict(float)
    for die_id, table in routing_tables.items():
        source = topology.get_die(die_id)
        if source is None or table.die_id != die_id:
            raise ValueError(f"Invalid routing table key or die_id for die {die_id}")
        rate = events_per_cycle * source.clock_mhz * 1e6
        for dst_die, entries in Counter(entry.dst_die for entry in table.entries).items():
            die = die_id
            while die != dst_die:
                if dst_die not in following[die]:
                    raise ValueError(f"No directed link path from die {die_id} to {dst_die}")
                events_per_second[die, following[die][dst_die]] += entries * rate
                die = following[die][dst_die]
    report = CongestionReport()
    for link in topology.links:
        key = (link.src_die, link.dst_die)
        bits_per_second = events_per_second[key] * link.data_width
        utilisation = bits_per_second / (link.bandwidth_gbps * 1e9)
        report.utilisation[key] = utilisation
        if utilisation > report.max_utilisation:
            report.max_utilisation = utilisation
            report.bottleneck = key
    return report


def _bfs_path(
    topology: ChipletTopology,
    src: int,
    dst: int,
    excluded: set[tuple[int, int]],
) -> list[int] | None:
    visited = {src: [src]}
    queue: deque[int] = deque([src])
    while queue:
        current = queue.popleft()
        for link in topology.get_links_from(current):
            next_die = link.dst_die
            if (current, next_die) in excluded or next_die in visited:
                continue
            visited[next_die] = [*visited[current], next_die]
            if next_die == dst:
                return visited[next_die]
            queue.append(next_die)
    return None


def find_disjoint_paths(
    topology: ChipletTopology,
    src_die: int,
    dst_die: int,
    max_paths: int = 2,
) -> list[list[int]]:
    """Find up to ``max_paths`` directed link-disjoint paths."""
    if max_paths < 0:
        raise ValueError("max_paths must be >= 0")
    if src_die == dst_die:
        return [[src_die]]
    paths: list[list[int]] = []
    excluded_links: set[tuple[int, int]] = set()
    for _ in range(max_paths):
        path = _bfs_path(topology, src_die, dst_die, excluded_links)
        if path is None:
            break
        paths.append(path)
        excluded_links.update(zip(path, path[1:]))
    return paths


@dataclass
class TimingSimResult:
    """Summarise accumulated timing and reliability along one path."""

    total_latency_ns: float
    max_jitter_ns: float
    min_bandwidth_gbps: float
    worst_ber: float
    path: list[int]


def simulate_timing(
    topology: ChipletTopology, src_die: int, dst_die: int
) -> TimingSimResult | None:
    """Return the lowest-latency path between two dies, or ``None`` when none exists.

    Of several paths with that latency it is one with the fewest links. Each die of a
    generated package sends an event to the next die of its own such path.

    Parameters
    ----------
    topology : ChipletTopology
        Directed die and interposer link graph.
    src_die : int
        First die of the path.
    dst_die : int
        Last die of the path.

    Returns
    -------
    TimingSimResult | None
        Accumulated latency, largest jitter, smallest bandwidth and worst error rate of the
        path, and its dies.
    """
    path = lowest_latency_paths(topology, src_die).get(dst_die)
    if path is None:
        return None
    return TimingSimResult(
        total_latency_ns=math.fsum(link.latency_ns for link in path),
        max_jitter_ns=max((link.jitter_ns for link in path), default=0.0),
        min_bandwidth_gbps=min((link.bandwidth_gbps for link in path), default=math.inf),
        worst_ber=max((link.bit_error_rate for link in path), default=0.0),
        path=[src_die, *(link.dst_die for link in path)],
    )


def adaptive_route(
    topology: ChipletTopology,
    src_die: int,
    dst_die: int,
    congestion: CongestionReport,
    congestion_threshold: float = 0.8,
) -> list[int] | None:
    """Find a path avoiding links above ``congestion_threshold`` when possible."""
    if not math.isfinite(congestion_threshold) or congestion_threshold < 0:
        raise ValueError("congestion_threshold must be finite and >= 0")
    excluded = {
        link
        for link, utilisation in congestion.utilisation.items()
        if utilisation > congestion_threshold
    }
    path = _bfs_path(topology, src_die, dst_die, excluded)
    return path if path is not None else _bfs_path(topology, src_die, dst_die, set())


def bandwidth_aware_route(
    topology: ChipletTopology,
    src_die: int,
    dst_die: int,
    required_gbps: float,
) -> list[int] | None:
    """Find a path whose every link meets ``required_gbps``."""
    if not math.isfinite(required_gbps) or required_gbps < 0:
        raise ValueError("required_gbps must be finite and >= 0")
    if src_die == dst_die:
        return [src_die]
    visited = {src_die: [src_die]}
    queue: deque[int] = deque([src_die])
    while queue:
        current = queue.popleft()
        for link in topology.get_links_from(current):
            next_die = link.dst_die
            if next_die in visited or link.bandwidth_gbps < required_gbps:
                continue
            visited[next_die] = [*visited[current], next_die]
            if next_die == dst_die:
                return visited[next_die]
            queue.append(next_die)
    return None


__all__ = [
    "CongestionReport",
    "PackageEnergyReport",
    "RoutingEntry",
    "RoutingTable",
    "TimingSimResult",
    "adaptive_route",
    "bandwidth_aware_route",
    "compute_decorrelation_seeds",
    "estimate_congestion",
    "estimate_package_energy",
    "find_disjoint_paths",
    "link_energy_pj",
    "simulate_timing",
]
