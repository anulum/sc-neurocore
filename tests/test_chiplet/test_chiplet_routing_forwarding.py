# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the way of an event between dies, in the reports and in the circuit

"""An event of a generated package comes closer to its destination with every link."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from random import Random

from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.chiplet import (
    ChipletDie,
    ChipletTopology,
    InterposerLink,
    RoutingTable,
    simulate_timing,
)
from tests.test_chiplet.chiplet_simulation_support import run_package


def _package(n_dies: int, links: list[tuple[int, int, float]]) -> ChipletTopology:
    """Return ``n_dies`` dies joined by links of the given latencies in nanoseconds."""
    return ChipletTopology(
        dies=[ChipletDie(die) for die in range(n_dies)],
        links=[InterposerLink(a, b, latency_ns=latency) for a, b, latency in links],
    )


def _routes(source: int, *routes: tuple[int, int]) -> RoutingTable:
    """Return the table of die ``source`` with one route per pair of neuron and die."""
    table = RoutingTable(source)
    for neuron, die in routes:
        table.add_route(neuron, die, neuron)
    return table


#: Until 2026-12-28 die 2 sent an event for die 4 to die 3, and die 3 sent it back to die 2.
WITHOUT_DELAY = [
    (2, 3, 0.0),
    (0, 4, 0.0),
    (1, 4, 0.0),
    (3, 2, 0.0),
    (3, 1, 1.0),
    (2, 0, 2.0),
    (3, 0, 0.0),
    (2, 1, 0.0),
]


def test_an_event_between_links_without_delay_arrives(tmp_path: Path) -> None:
    """The circuit delivers the event once and sends it over no link twice."""
    delivered, passed, _ = run_package(tmp_path, _package(5, WITHOUT_DELAY), _routes(2, (3, 4)))
    assert delivered == {0: 0, 1: 0, 2: 0, 3: 0, 4: 1}
    assert {link: count for link, count in passed.items() if count} == {(2, 1): 1, (1, 4): 1}


@given(
    latencies=st.lists(st.sampled_from([None, 0.0, 1.0, 2.0]), min_size=20, max_size=20),
    order=st.randoms(use_true_random=False),
)
def test_every_step_brings_an_event_closer(latencies: list[float | None], order: Random) -> None:
    """The rest of the way is shorter in time, or as long with fewer links, so no event circles."""
    pairs = [(a, b) for a, b in product(range(5), repeat=2) if a != b]
    links = [(a, b, ns) for (a, b), ns in zip(pairs, latencies, strict=True) if ns is not None]
    order.shuffle(links)
    topology = _package(5, links)
    for source, destination in pairs:
        whole = simulate_timing(topology, source, destination)
        if whole is not None:
            rest = simulate_timing(topology, whole.path[1], destination)
            assert rest is not None
            assert (rest.total_latency_ns, len(rest.path)) < (
                whole.total_latency_ns,
                len(whole.path),
            )
