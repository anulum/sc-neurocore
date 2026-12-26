# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Steps of a network circuit

"""A circuit computes the steps of its graph, and says how much later and where not."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

nir = pytest.importorskip("nir")

from sc_neurocore.compiler.equation_compiler import Q88
from sc_neurocore.nir_bridge import (
    ConnectionSpec,
    LateConnection,
    NeuronGraph,
    NeuronSpec,
    QuantisedGraph,
    compile_network_to_fpga,
    from_nir,
    from_scnetwork,
    quantise_graph,
)
from sc_neurocore.nir_bridge.fpga_aer_interconnect import build_aer_interconnect
from sc_neurocore.nir_bridge.fpga_folded_interconnect import build_folded_interconnect
from sc_neurocore.nir_bridge.fpga_step_timing import connections_in_circuit, plan_circuit_timing
from sc_neurocore.nir_bridge.refusals import NirRefusal
from sc_neurocore.nir_bridge.stdp import STDPRule
from sc_neurocore.studio.nir_compile import compile_nir_file_bytes
from tests.nir_circuit_runs import circuit_spikes

_STEPS = 14
_NEEDS_ICARUS = pytest.mark.skipif(
    shutil.which("iverilog") is None, reason="iverilog/vvp not installed"
)


def _cells(width: int) -> Any:
    """Return leaky neurons that fire above a half."""
    one = np.ones(width)
    return nir.LIF(tau=2 * one, r=one, v_leak=0 * one, v_threshold=one / 2)


def _mix(width: int, strength: float) -> Any:
    """Return weights to every neuron and its neighbour, and a bias that works in every step."""
    weight = strength * (np.eye(width) - 0.5 * np.roll(np.eye(width), 1, axis=0))
    return nir.Affine(weight=weight, bias=np.full(width, 0.125))


def _graph(width: int, edges: list[tuple[str, str]], **delays: float) -> Any:
    """Return a graph of the populations in ``edges``, with weights and a delay on every edge."""
    names = {name for edge in edges for name in edge if name not in ("input", "output")}
    nodes = {name: _cells(width) for name in sorted(names)}
    nodes |= {"input": nir.Input(np.array([width])), "output": nir.Output(np.array([width]))}
    joined = []
    for index, (source, target) in enumerate(edges):
        if target == "output":
            joined.append((source, target))
            continue
        way = [source, f"w{index}", target]
        nodes[way[1]] = _mix(width, 1.0 + index / 4)
        steps = delays.get(f"{source}_{target}", 0)
        if steps:
            way.insert(1, f"d{index}")
            nodes[way[1]] = nir.Delay(np.full(width, float(steps)))
        joined.extend(zip(way, way[1:]))
    return nir.NIRGraph(nodes=nodes, edges=joined, type_check=False)


_FORWARD = [("input", "a"), ("a", "b"), ("b", "c"), ("a", "c"), ("input", "c"), ("c", "output")]
_ROUND = [("input", "a"), ("a", "b"), ("b", "c"), ("c", "a"), ("c", "output")]


def _drive(width: int) -> np.ndarray[Any, Any]:
    """Return inputs in steps of a quarter, one row for each step."""
    return np.random.default_rng(5).integers(0, 9, size=(_STEPS, width)) / 4.0


def _simulated(graph: Any, drive: np.ndarray[Any, Any]) -> dict[str, list[list[float]]]:
    """Return the spikes of every population of the simulated graph."""
    names = [name for name, node in graph.nodes.items() if isinstance(node, nir.LIF)]
    probes = {f"probe {name}": nir.Output(np.array([drive.shape[1]])) for name in names}
    probed = nir.NIRGraph(
        nodes={**graph.nodes, **probes},
        edges=[*graph.edges, *((name, f"probe {name}") for name in names)],
        type_check=False,
    )
    network = from_nir(probed)
    spikes: dict[str, list[list[float]]] = {name: [] for name in names}
    for row in drive:
        sent = network.step({"input": row})
        for name in names:
            spikes[name].append(sent[f"probe {name}"].tolist())
    return spikes


def _lowered(graph: Any) -> NeuronGraph:
    """Return the populations and connections of a graph."""
    lowered: NeuronGraph = from_scnetwork(from_nir(graph))
    return lowered


@_NEEDS_ICARUS
@pytest.mark.parametrize("idle", [0, 2])
@pytest.mark.parametrize("interconnect", ["direct", "folded"])
@pytest.mark.parametrize(
    "delays", [{}, {"b_c": 2}, {"a_c": 1}, {"a_c": 3, "input_c": 1}, {"input_a": 2}]
)
def test_paths_of_different_length_meet_in_the_same_step(
    delays: dict[str, float], interconnect: Any, idle: int, tmp_path: Path
) -> None:
    """A population reads its input, its neighbour and the one before that in step."""
    graph = _graph(2, _FORWARD, **delays)

    spikes = circuit_spikes(graph, _drive(2), tmp_path / "circuit", interconnect, idle)

    simulated = _simulated(graph, _drive(2))
    assert spikes == simulated
    assert all(0 < np.sum(rows) < 2 * _STEPS for rows in simulated.values())


@_NEEDS_ICARUS
def test_the_event_bus_waits_for_the_input_of_a_later_population(tmp_path: Path) -> None:
    """In a network of 66 neurons the direct input of the second layer waits a step."""
    graph = _graph(33, [("input", "a"), ("a", "b"), ("input", "b"), ("b", "output")])

    assert compile_network_to_fpga(_lowered(graph)).interconnect == "aer"
    spikes = circuit_spikes(graph, _drive(33), tmp_path / "circuit")

    assert spikes == _simulated(graph, _drive(33))


@_NEEDS_ICARUS
@pytest.mark.parametrize("interconnect", ["direct", "folded"])
def test_a_loop_with_enough_delay_stays_in_step(interconnect: Any, tmp_path: Path) -> None:
    """Three populations need two steps of delay beside the one of the way back."""
    graph = _graph(2, _ROUND, c_a=2)

    spikes = circuit_spikes(graph, _drive(2), tmp_path / "circuit", interconnect)

    assert spikes == _simulated(graph, _drive(2))


@_NEEDS_ICARUS
def test_a_late_loop_is_the_loop_with_the_steps_that_the_report_names(tmp_path: Path) -> None:
    """The circuit computes the graph with a delay of ``extra_steps`` in the late connection."""
    graph = _graph(2, _ROUND)
    result = compile_network_to_fpga(_lowered(graph), interconnect="direct")

    assert result.timing.late_connections == (LateConnection("c", "a", 2, ("a", "b", "c")),)
    sentence = "c -> a is 2 step(s) late, and so is every loop through it, as a -> b -> c -> a"
    assert f"// Timing: {sentence}\n" in result.top_module
    assert result.warnings[-2:] == [
        sentence,
        "interconnect='folded' keeps every loop in step: its populations take turns within a step",
    ]
    assert result.timing.as_dict() == {
        "aligned": True,
        "latency_steps": 2,
        "first_steps": {"a": 0, "b": 1, "c": 2},
        "late_connections": [
            {"src": "c", "dst": "a", "extra_steps": 2, "loop": ["a", "b", "c"]},
        ],
        "reason": "",
    }
    spikes = circuit_spikes(graph, _drive(2), tmp_path / "direct", "direct")
    assert spikes == _simulated(_graph(2, _ROUND, c_a=2), _drive(2))
    assert spikes != _simulated(graph, _drive(2))


@_NEEDS_ICARUS
def test_the_folded_circuit_keeps_a_loop_without_delays_in_step(tmp_path: Path) -> None:
    """Its populations take turns within a step, so no connection is late."""
    graph = _graph(2, _ROUND)
    result = compile_network_to_fpga(_lowered(graph), interconnect="folded")

    assert result.timing.late_connections == () and result.timing.latency_steps == 0
    assert "spike_bus_hist_1" not in result.top_module  # the bus still holds the last step
    spikes = circuit_spikes(graph, _drive(2), tmp_path / "folded", "folded")
    assert spikes == _simulated(graph, _drive(2))


def _joined(
    names: str, edges: list[tuple[str, str, int]], **options: Any
) -> tuple[NeuronGraph, QuantisedGraph]:
    """Return single neurons in the given order, joined by edges with a delay."""
    graph = NeuronGraph(
        [NeuronSpec(name, "lif", 1) for name in names],
        [ConnectionSpec(a, b, np.ones((1, 1)), delay_steps=steps) for a, b, steps in edges],
        "input",
        names[-1],
        **{"timing": "simulated", **options},
    )
    return graph, quantise_graph(graph, Q88())


def test_a_graph_of_its_own_keeps_the_registered_timing() -> None:
    """Connections written by hand take a step each, as before, and nothing is reported."""
    graph, quantised = _joined("ab", [("a", "b", 0)], timing="registered")
    timing = plan_circuit_timing(quantised)

    assert not timing.aligned and timing.latency_steps == 0 and timing.departures == ()
    top = compile_network_to_fpga(graph, interconnect="direct").top_module
    assert (
        "// Timing: every connection between two populations takes a step beside its delay\n" in top
    )
    assert "started" not in top


def test_a_learning_connection_leaves_the_graph_unaligned() -> None:
    """STDP pairs the spikes of one clock, so its populations cannot start apart."""
    graph, _ = _joined("ab", [("a", "b", 0)])
    graph.connections[0].plasticity = STDPRule()

    result = compile_network_to_fpga(graph)

    sentence = (
        "every connection between two populations takes a step beside its delay, because STDP "
        "pairs the spikes of one clock"
    )
    assert result.timing.departures == (sentence,)
    assert sentence in result.warnings
    assert f"// Timing: {sentence}\n" in result.top_module
    assert result.top_module.count("// Timing: ") == 1
    assert result.timing.as_dict()["reason"] == "STDP pairs the spikes of one clock"


@pytest.mark.parametrize(("layers", "aligned"), [(1025, True), (1026, False)])
def test_a_path_is_aligned_as_long_as_a_circuit_keeps_its_values(
    layers: int, aligned: bool
) -> None:
    """The last population is ``layers - 1`` steps behind, and 1024 is the longest wait."""
    populations = [NeuronSpec(f"p{index}", "lif", 1) for index in range(layers)]
    one = np.ones((1, 1), dtype=np.int64)
    chain = [ConnectionSpec(f"p{i}", f"p{i + 1}", one) for i in range(layers - 1)]
    quantised = QuantisedGraph(
        populations, chain, Q88(), "input", populations[-1].name, 1.0, timing="simulated"
    )

    timing = plan_circuit_timing(quantised)

    assert timing.aligned is aligned
    assert timing.latency_steps == (layers - 1 if aligned else 0)
    if not aligned:
        assert timing.reason == (
            "a value would have to wait 1025 steps for the longest path, more than the 1024 that "
            "a circuit keeps"
        )


def test_a_delay_and_its_path_have_to_fit_together() -> None:
    """An input with the longest delay cannot wait another step for the population before."""
    _, quantised = _joined("ab", [("a", "b", 0), ("input", "b", 1024)])

    assert plan_circuit_timing(quantised).reason.startswith("a value would have to wait 1025 steps")


def test_the_shortest_delay_of_a_connection_decides_when_its_target_starts() -> None:
    """The other columns wait in registers, and a column that nobody reads has none."""
    _, quantised = _joined("ab", [("a", "b", 0)])
    quantised.connections[0] = ConnectionSpec(
        "a", "b", np.array([[1, 1, 0]], dtype=np.int64), delay_steps=(3, 0, 7)
    )

    timing = plan_circuit_timing(quantised)

    assert timing.first_steps == {"a": 0, "b": 1}
    assert connections_in_circuit(quantised, timing)[0].delay_steps == (3, 0, 0)


def test_only_a_connection_that_is_late_in_the_end_is_reported() -> None:
    """The way c -> a closes a loop too, and is on time once b -> c is given up."""
    _, quantised = _joined("abc", [("c", "a", 1), ("c", "b", 0), ("a", "b", 0), ("b", "c", 1)])

    late = plan_circuit_timing(quantised).late_connections

    assert late == (LateConnection("b", "c", 1, ("c", "b")),)


@pytest.mark.parametrize("sequential", [False, True])
def test_a_population_cannot_read_itself_within_the_step(sequential: bool) -> None:
    """Its own spike of the step is not known before the step."""
    _, quantised = _joined("a", [("a", "a", 0)])
    with pytest.raises(NirRefusal, match="'a' within the step|loop a -> a has no delay"):
        plan_circuit_timing(quantised, sequential=sequential)


@pytest.mark.parametrize("sequential", [False, True])
def test_a_loop_without_any_delay_is_refused(sequential: bool) -> None:
    """Its values would have to be known before they are computed."""
    _, quantised = _joined("ab", [("a", "b", 0), ("b", "a", 0)])
    reason = (
        "Population 'a' reads 'b' within the step, so 'b' must stand in front of it in the graph"
        if sequential
        else "has no delay, so its values would have to be known before they are computed"
    )
    with pytest.raises(NirRefusal, match=reason):
        plan_circuit_timing(quantised, sequential=sequential)


def test_a_weight_of_zero_keeps_nobody_waiting() -> None:
    """A connection that brings nothing neither delays its target nor closes a loop."""
    _, quantised = _joined("ab", [("a", "b", 0), ("b", "a", 0)])
    quantised.connections[1].weights = np.zeros((1, 1), dtype=np.int64)

    assert plan_circuit_timing(quantised).first_steps == {"a": 0, "b": 1}
    quantised.connections[0].weights = np.zeros((1, 1), dtype=np.int64)
    assert plan_circuit_timing(quantised).first_steps == {"a": 0, "b": 0}


@given(st.data())
def test_every_population_starts_as_early_as_its_connections_allow(data: st.DataObject) -> None:
    """Each connection brings its value in time or is reported, and no population waits longer."""
    names = "abcdef"[: data.draw(st.integers(1, 6))]
    one = st.sampled_from(names)
    forward = [(names[i], names[i + 1], 0) for i in range(len(names) - 1)]
    others = st.tuples(one, one, st.integers(1, 3)).filter(lambda e: (*e[:2], 0) not in forward)
    edges = [*forward, *data.draw(st.lists(others, max_size=9, unique_by=lambda e: e[:2]))]
    _, quantised = _joined(names, edges)

    timing = plan_circuit_timing(quantised)

    first = timing.first_steps
    late = {
        (a, b): first[a] + 1 - steps - first[b]
        for a, b, steps in edges
        if first[a] + 1 - steps > first[b]
    }
    assert {(c.src, c.dst): c.extra_steps for c in timing.late_connections} == late
    for name in names:
        reasons = [first[a] + 1 - steps for a, b, steps in edges if b == name]
        assert first[name] == 0 or first[name] in reasons


def test_the_folded_builder_refuses_to_read_ahead() -> None:
    """A population behind the reader has not computed its step yet."""
    _, quantised = _joined("ab", [("b", "a", 0)])
    with pytest.raises(NirRefusal, match="'b' must stand in front of it"):
        build_folded_interconnect("folded", quantised)


def test_the_event_bus_refuses_what_it_cannot_carry() -> None:
    """The builder of the fan-out names the obstacle instead of dropping a delay."""
    _, quantised = _joined("ab", [("a", "b", 2)], timing="registered")
    with pytest.raises(NirRefusal, match="need registers for the spikes of earlier steps"):
        build_aer_interconnect("bus", quantised)


def test_the_studio_answers_with_the_timing(tmp_path: Path) -> None:
    """A caller of the Studio reads the latency and every late loop."""
    nir.write(tmp_path / "loop.nir", _graph(2, _ROUND))

    answer = compile_nir_file_bytes((tmp_path / "loop.nir").read_bytes())

    assert answer["timing"]["latency_steps"] == 2
    assert [late["extra_steps"] for late in answer["timing"]["late_connections"]] == [2]
