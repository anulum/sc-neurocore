# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — values of a NIR node that the importer refuses

"""A NIR file may hold numbers that no neuron can compute with; the import names them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nir
import numpy as np
import pytest

from sc_neurocore.nir_bridge import from_nir
from sc_neurocore.nir_bridge.refusals import NirRefusal

NAN = float("nan")
INF = float("inf")


def _leaky(**changes: float) -> nir.LIF:
    """Return two leaky neurons, one of which holds the changed parameters."""
    values = {"tau": 2.0, "r": 1.0, "v_leak": 0.0, "v_threshold": 1.0, "v_reset": 0.0}
    return nir.LIF(
        **{name: np.array([value, changes.get(name, value)]) for name, value in values.items()}
    )


def _graph(node: nir.NIRNode, shape: tuple[int, ...] = (2,)) -> nir.NIRGraph:
    """Return input, one node of two values and output."""
    return nir.NIRGraph(
        nodes={
            "input": nir.Input({"input": np.array(shape)}),
            "node": node,
            "output": nir.Output({"output": np.array(shape)}),
        },
        edges=[("input", "node"), ("node", "output")],
    )


CUBA: dict[str, Any] = {
    "tau_syn": np.ones(2),
    "tau_mem": np.ones(2),
    "r": np.ones(2),
    "v_leak": np.zeros(2),
    "v_threshold": np.ones(2),
}


@pytest.mark.parametrize(
    ("node", "reason"),
    [
        (_leaky(v_threshold=NAN), "v_threshold holds a value that is not a number"),
        (_leaky(tau=NAN), "tau holds a value that is not a number"),
        (_leaky(tau=0.0), "tau has to be positive, got 0.0"),
        (_leaky(tau=-1.0), "tau has to be positive, got -1.0"),
        (nir.CubaLIF(**{**CUBA, "tau_syn": np.array([1, 0])}), "tau_syn has to be positive, got 0"),
        (
            nir.Affine(np.array([[1.0, NAN], [1.0, 1.0]]), np.zeros(2)),
            "weight holds a value that is not a number",
        ),
        (
            nir.Affine(np.ones((2, 2)), np.array([0.0, NAN])),
            "bias holds a value that is not a number",
        ),
        (_leaky(r=INF), "r holds an infinite value"),
        (_leaky(v_leak=-INF), "v_leak holds an infinite value"),
        (_leaky(v_reset=INF), "v_reset holds an infinite value"),
        (nir.Affine(np.diag([1.0, INF]), np.zeros(2)), "weight holds an infinite value"),
        (nir.Affine(np.eye(2), np.array([0.0, INF])), "bias holds an infinite value"),
        (nir.Scale(np.array([1.0, INF])), "scale holds an infinite value"),
        (
            nir.Affine(np.diag([0.5 + 2j, 1.0]), np.zeros(2)),
            "weight has to hold real numbers, not complex128",
        ),
        (
            nir.Linear(np.array([[b"0.5", b"0"]] * 2)),
            "weight has to hold real numbers, not bytes24",
        ),
        (nir.Delay(np.array([1.0, NAN])), "delay holds a value that is not a number"),
        (nir.Delay(np.array([1.0, -1.0])), "delay has to be a time from zero on, got [1.0, -1.0]"),
        (nir.Delay(np.array([1.0, INF])), "delay has to be a time from zero on, got [1.0, inf]"),
    ],
)
def test_a_file_with_an_unusable_value_is_refused(
    tmp_path: Path, node: nir.NIRNode, reason: str
) -> None:
    """Such a network ran before and its neuron stayed silent."""
    path = tmp_path / "graph.nir"
    nir.write(path, _graph(node))
    with pytest.raises(NirRefusal) as refused:
        from_nir(path)
    assert str(refused.value) == f"NIR node 'node': {reason}"


@pytest.mark.parametrize("dt", [1.0, 1e-12])
def test_a_delay_with_too_many_steps_is_refused(dt: float) -> None:
    """The number of steps wrapped round and the node passed its input on at once."""
    delay = nir.Delay(np.array([1.0, 1e19 * dt]))
    with pytest.raises(NirRefusal) as refused:
        from_nir(_graph(delay), dt=dt)
    assert str(refused.value) == (
        f"NIR node 'node': a delay of {1e19 * dt} at dt={dt} has too many steps to count"
    )


def test_a_padding_may_be_a_word(tmp_path: Path) -> None:
    """NIR writes "same" where the output keeps the length of the input."""
    convolution = nir.Conv1d(2, np.ones((1, 1, 3)), 1, "same", 1, 1, np.zeros(1))
    nir.write(tmp_path / "graph.nir", _graph(convolution, (1, 2)))
    [values] = from_nir(tmp_path / "graph.nir").step({"input": np.array([1.0, 2.0])}).values()
    assert np.asarray(values).ravel().tolist() == [3.0, 3.0]


def test_a_node_of_a_nested_graph_is_read_as_well() -> None:
    """The refusal names the node of the inner graph."""
    with pytest.raises(NirRefusal, match="^NIR node 'node': tau has to be positive"):
        from_nir(_graph(_graph(_leaky(tau=0.0))))


@pytest.mark.parametrize(
    ("node", "output"),
    [
        (_leaky(v_threshold=INF), [1.0, 0.0]),
        (_leaky(tau=INF), [1.0, 0.0]),
        (nir.Threshold(np.array([1.0, INF])), [1.0, 0.0]),
        (nir.Affine(np.array([[True, False], [False, False]]), np.zeros(2)), [3.0, 0.0]),
        (_leaky(v_threshold=-1.0), [1.0, 1.0]),
        (nir.Delay(np.array([0.0, 1.0])), [3.0, 0.0]),
        (nir.Affine(np.array([[2, 0], [0, -1]]), np.zeros(2)), [6.0, -3.0]),
    ],
)
def test_other_values_run(node: nir.NIRNode, output: list[float]) -> None:
    """A neuron that never fires or stands still has a meaning, and so has a mask as weight."""
    network = from_nir(_graph(node), dt=1.0)
    [spikes] = network.step({"input": np.array([3.0, 3.0])}).values()
    assert np.asarray(spikes).tolist() == output
