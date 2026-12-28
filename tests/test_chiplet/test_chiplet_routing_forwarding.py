# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the way of an event between dies, in the reports and in the circuit

"""The traffic estimate charges the links that an event takes in the generated package."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from random import Random

import pytest
from hypothesis import given
from hypothesis import strategies as st

from sc_neurocore.chiplet import (
    ChipletDie,
    ChipletTopology,
    InterposerLink,
    RoutingTable,
    compute_decorrelation_seeds,
    estimate_congestion,
    estimate_package_energy,
    simulate_timing,
)
from tests.test_chiplet.chiplet_simulation_support import run_package


def _package(
    n_dies: int, links: list[tuple[int, int, float]], clocks: dict[int, float] | None = None
) -> ChipletTopology:
    """Return ``n_dies`` dies joined by links of the given latencies in nanoseconds."""
    chosen = clocks or {}
    return ChipletTopology(
        dies=[ChipletDie(die, chosen.get(die, 200.0)) for die in range(n_dies)],
        links=[InterposerLink(a, b, latency_ns=latency) for a, b, latency in links],
    )


def _routes(source: int, *routes: tuple[int, int]) -> RoutingTable:
    """Return the table of die ``source`` with one route per pair of neuron and die."""
    table = RoutingTable(source)
    for neuron, die in routes:
        table.add_route(neuron, die, neuron)
    return table


RING = [(0, 1, 2.0), (1, 2, 2.0), (2, 0, 2.0)]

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


@pytest.mark.parametrize(
    ("topology", "table", "expected"),
    [
        pytest.param(
            _package(3, RING), _routes(0, (5, 2)), {(0, 1): 1, (1, 2): 1}, id="over a die between"
        ),
        pytest.param(
            _package(3, [*RING, (0, 2, 10.0)]),
            _routes(0, (5, 2)),
            {(0, 1): 1, (1, 2): 1},
            id="past a slow direct link",
        ),
        pytest.param(
            _package(3, RING),
            _routes(0, (5, 0), (5, 1), (5, 2), (7, 2)),
            {(0, 1): 3, (1, 2): 2},
            id="to several dies and its own",
        ),
        pytest.param(
            _package(3, RING, {0: 125.0, 1: 400.0}),
            _routes(0, (1, 1), (2, 2)),
            {(0, 1): 2, (1, 2): 1},
            id="from a slow clock",
        ),
        pytest.param(
            _package(5, WITHOUT_DELAY),
            _routes(2, (3, 4)),
            {(2, 1): 1, (1, 4): 1},
            id="between links without delay",
        ),
    ],
)
def test_the_estimate_charges_the_links_that_the_circuit_uses(
    topology: ChipletTopology,
    table: RoutingTable,
    expected: dict[tuple[int, int], int],
    tmp_path: Path,
) -> None:
    """Each event arrives once, and passes the bridges that the estimate charges for it."""
    delivered, passed, _ = run_package(tmp_path, topology, table)
    arrivals = [entry.dst_die for entry in table.entries]
    assert delivered == {die.die_id: arrivals.count(die.die_id) for die in topology.dies}
    assert {link: count for link, count in passed.items() if count} == expected

    source = topology.get_die(table.die_id)
    assert source is not None
    report = estimate_congestion(topology, {table.die_id: table}, events_per_cycle=1)
    one_event = 64 * source.clock_mhz * 1e6 / 32e9
    assert report.utilisation == pytest.approx(
        {link: count * one_event for link, count in passed.items()}
    )
    assert report.max_utilisation == pytest.approx(max(expected.values()) * one_event)
    assert report.bottleneck is not None
    assert report.utilisation[report.bottleneck] == report.max_utilisation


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


def test_the_estimate_refuses_traffic_without_a_way() -> None:
    """A table of another die, of a die that is absent, or without a path has no estimate."""
    topology = _package(3, [(0, 1, 2.0)])
    with pytest.raises(ValueError, match="Invalid routing table key or die_id for die 1"):
        estimate_congestion(topology, {1: _routes(0, (1, 1))})
    with pytest.raises(ValueError, match="Invalid routing table key or die_id for die 9"):
        estimate_congestion(topology, {9: _routes(9, (1, 1))})
    with pytest.raises(ValueError, match="No directed link path from die 0 to 2"):
        estimate_congestion(topology, {0: _routes(0, (1, 2))})


def test_the_reports_refuse_two_links_of_one_direction() -> None:
    """The reports keep one value per direction, so a second link would be counted only in sums."""
    both_ways = _package(2, [(0, 1, 2.0), (1, 0, 2.0)])
    assert len(estimate_package_energy(both_ways, 1000).per_link_pj) == 2
    twice = _package(2, [(0, 1, 2.0), (0, 1, 1.0)])
    for report in (
        lambda: estimate_package_energy(twice, 1000),
        lambda: estimate_congestion(twice, {}),
        lambda: compute_decorrelation_seeds(twice),
    ):
        with pytest.raises(ValueError, match=r"Duplicate directed link \(0 -> 1\)"):
            report()
