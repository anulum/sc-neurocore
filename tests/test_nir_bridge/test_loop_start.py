# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the first step of recurrent networks

"""Compare the first steps of recurrent networks with the equations they stand for.

Every loop of a graph is cut by a delay of one step. Before the first step all neurons
are silent, so the cut edge carries what its source gives then.
"""

from __future__ import annotations

from itertools import permutations
from typing import Any

import numpy as np
import pytest

nir = pytest.importorskip("nir")

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.parser import SCNetwork

_ONE = np.ones(2)
_WEIGHT = np.array([[0.25, 0.5], [-0.5, 0.25]])
_BIAS = np.array([0.25, 1.0])


def _network(
    nodes: dict[str, Any], edges: list[tuple[str, str]], order: tuple[str, ...] = ()
) -> SCNetwork:
    """Return the network of a graph with an input and an output of two values."""
    ends = {"input": nir.Input(np.array([2])), "output": nir.Output(np.array([2]))}
    named = {**ends, **nodes}
    graph = nir.NIRGraph(
        nodes={name: named[name] for name in order or named}, edges=edges, type_check=False
    )
    network: SCNetwork = from_nir(graph)
    return network


def _outputs(network: SCNetwork, steps: int, value: float = 0.0) -> list[list[float]]:
    """Return the output of every step under a constant input."""
    drive = {"input": np.full(2, value)}
    return [step.tolist() for step in network.run(drive, steps)["output"]]


def _nested(node: Any) -> Any:
    """Return a graph that holds nothing but the given node between its two ends."""
    ends = {"input": nir.Input(np.array([2])), "output": nir.Output(np.array([2]))}
    edges = [("input", "inner"), ("inner", "output")]
    return nir.NIRGraph(nodes={**ends, "inner": node}, edges=edges, type_check=False)


def _integrator(start: float = 0.0) -> Any:
    """Return two leaky integrators with v += (start - v + 2 i) / 2 in every step."""
    return nir.LI(tau=2 * _ONE, r=2 * _ONE, v_leak=start * _ONE)


@pytest.mark.parametrize("order", list(permutations(["input", "cells", "loop", "output"])))
@pytest.mark.parametrize("start", [0.0, 0.5])
@pytest.mark.parametrize("nested", [(), ("cells",), ("loop",), ("cells", "loop")])
def test_a_recurrent_bias_counts_from_the_first_step(
    order: tuple[str, ...], start: float, nested: tuple[str, ...]
) -> None:
    """The result is that of the equation, however the file orders and nests the nodes."""
    nodes = {"cells": _integrator(start), "loop": nir.Affine(_WEIGHT, _BIAS)}
    nodes.update({name: _nested(nodes[name]) for name in nested})
    edges = [("input", "cells"), ("cells", "loop"), ("loop", "cells"), ("cells", "output")]
    voltage = np.full(2, start)
    expected = []
    for _ in range(5):
        voltage = voltage + (start - voltage + 2 * (0.125 + _WEIGHT @ voltage + _BIAS)) / 2
        expected.append(voltage.tolist())

    network = _network(nodes, edges, order)

    assert _outputs(network, 5, 0.125) == expected
    network.reset()
    assert _outputs(network, 5, 0.125) == expected


def test_a_silent_spiking_loop_carries_scale_threshold_and_bias() -> None:
    """Zero spikes pass a bias, a scale and a threshold below zero as those constants."""
    cells = nir.LIF(tau=_ONE, r=_ONE, v_leak=0 * _ONE, v_threshold=9 * _ONE, v_reset=0 * _ONE)
    nodes = {
        "cells": cells,
        "loop": nir.Affine(_WEIGHT, _BIAS),
        "scale": nir.Scale(np.array([2.0, 3.0])),
        "level": nir.Threshold(np.array([-1.0, 1.0])),
        "sum": _integrator(),
    }
    edges = [("input", "cells"), ("cells", "loop"), ("loop", "scale"), ("scale", "cells")]
    edges += [("cells", "level"), ("level", "cells"), ("scale", "sum"), ("sum", "output")]

    network = _network(nodes, edges)
    network.step({"input": np.zeros(2)})

    assert network.nodes["cells"].v.tolist() == [0.5 + 1.0, 3.0 + 0.0]


def test_a_loop_through_a_delay_starts_from_zero() -> None:
    """The delay holds nothing yet, so even a bias in front of it arrives late."""
    nodes = {
        "cells": _integrator(),
        "loop": nir.Affine(0 * _WEIGHT, _BIAS),
        "wait": nir.Delay(np.array([1.0, 2.0])),
    }
    edges = [("input", "cells"), ("cells", "loop"), ("loop", "wait"), ("wait", "cells")]
    edges.append(("cells", "output"))
    network = _network(nodes, edges)

    voltages = np.array(_outputs(network, 4))
    current = voltages - np.vstack([np.zeros(2), voltages[:-1]]) / 2

    arrival = [int(np.flatnonzero(column)[0]) for column in current.T]
    assert arrival[1] - arrival[0] == 1
    assert current[-1].tolist() == _BIAS.tolist()


@pytest.mark.parametrize("order", list(permutations(["cells", "wait", "loop"])))
def test_a_delayed_loop_runs_wherever_it_is_cut(order: tuple[str, ...]) -> None:
    """The weight reads one zero for every neuron until the delay sends its first spike."""
    nodes = {
        "cells": _integrator(0.5),
        "wait": nir.Delay(np.array([1.0, 2.0])),
        "loop": nir.Affine(_WEIGHT, _BIAS),
    }
    edges = [("input", "cells"), ("cells", "wait"), ("wait", "loop"), ("loop", "cells")]
    edges.append(("cells", "output"))

    first = _outputs(_network(nodes, edges, (*order, "input", "output")), 1)[0]

    assert first == (0.5 + _BIAS).tolist()


@pytest.mark.parametrize("order", list(permutations(["cells", "wait", "loop"])))
@pytest.mark.parametrize("steps", [[0.0, 0.0], [0.0, 2.0]])
def test_a_channel_without_a_delay_passes_the_bias_at_once(
    order: tuple[str, ...], steps: list[float]
) -> None:
    """Only the channels that wait hold zeros before the first step."""
    nodes = {
        "cells": _integrator(0.5),
        "loop": nir.Affine(_WEIGHT, _BIAS),
        "wait": nir.Delay(np.array(steps)),
    }
    edges = [("input", "cells"), ("cells", "loop"), ("loop", "wait"), ("wait", "cells")]
    edges.append(("cells", "output"))

    first = _outputs(_network(nodes, edges, (*order, "input", "output")), 1)[0]

    arrived = (_WEIGHT @ np.full(2, 0.5) + _BIAS) * (np.array(steps) == 0.0)
    assert first == (0.5 + arrived).tolist()


def test_the_input_takes_part_in_the_value_that_a_loop_starts_from() -> None:
    """The silent input reaches the weight of the loop, whose bias counts at once."""
    nodes = {"cells": _integrator(), "loop": nir.Affine(_WEIGHT, _BIAS)}
    edges = [("input", "cells"), ("input", "loop"), ("cells", "loop"), ("loop", "cells")]
    edges.append(("cells", "output"))

    assert _outputs(_network(nodes, edges), 1)[0] == _BIAS.tolist()


def test_a_convolution_in_a_loop_reads_channels_from_the_first_step() -> None:
    """The start voltages reach the convolution in the shape of channels and samples."""
    start = np.array([[0.0, 1.0, 0.5], [2.0, 0.0, 1.0]])
    ones = np.ones(start.shape)
    nodes = {
        "input": nir.Input(np.array(start.shape)),
        "cells": nir.LI(tau=2 * ones, r=2 * ones, v_leak=start),
        "loop": nir.Conv1d(3, _WEIGHT[:, :, np.newaxis], 1, 0, 1, 1, _BIAS),
        "output": nir.Output(np.array(start.shape)),
    }
    edges = [("input", "cells"), ("cells", "loop"), ("loop", "cells"), ("cells", "output")]

    network = from_nir(nir.NIRGraph(nodes=nodes, edges=edges, type_check=False))
    first = network.step({"input": np.zeros(start.shape)})["output"]

    assert first.tolist() == (start + _WEIGHT @ start + _BIAS[:, np.newaxis]).tolist()


def test_a_loop_without_a_neuron_starts_from_zero() -> None:
    """Two scales that feed each other sum the input up, step by step."""
    nodes = {"first": nir.Scale(_ONE), "second": nir.Scale(_ONE)}
    edges = [("input", "first"), ("first", "second"), ("second", "first"), ("second", "output")]

    assert _outputs(_network(nodes, edges), 3, 1.0) == [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]]


def test_a_population_of_open_width_starts_a_recurrent_weight() -> None:
    """Parameters given as one number leave the width of the population to its input."""
    cells = nir.LI(tau=np.array([2.0]), r=np.array([2.0]), v_leak=np.array([0.0]))
    nodes = {"loop": nir.Affine(_WEIGHT, _BIAS), "cells": cells}
    edges = [("input", "cells"), ("cells", "loop"), ("loop", "cells"), ("cells", "output")]

    assert _outputs(_network(nodes, edges), 1)[0] == _BIAS.tolist()


def test_a_loop_adds_sources_of_open_and_of_declared_width() -> None:
    """One silent value stands for all neurons when a second source declares the width."""
    cells = nir.LI(tau=np.array([2.0]), r=np.array([2.0]), v_leak=np.array([0.0]))
    nodes = {"loop": nir.Affine(_WEIGHT, _BIAS), "cells": cells, "more": _integrator(0.5)}
    edges = [("input", "cells"), ("cells", "loop"), ("loop", "cells"), ("cells", "output")]
    edges += [("more", "loop"), ("loop", "more")]

    first = _outputs(_network(nodes, edges), 1)[0]

    assert first == (_WEIGHT @ np.full(2, 0.5) + _BIAS).tolist()


def test_an_input_that_is_left_out_is_zero_in_its_whole_width() -> None:
    """The weights behind the input read as many zeros as they have columns."""
    nodes = {"weights": nir.Affine(_WEIGHT, _BIAS)}
    network = _network(nodes, [("input", "weights"), ("weights", "output")])

    assert network.step({})["output"].tolist() == _BIAS.tolist()
