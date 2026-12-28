# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the state, the shapes and the refusals of mapped NIR nodes

"""Test how mapped NIR nodes keep their state, spread their parameters and refuse bad geometry."""

from __future__ import annotations

import tracemalloc
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

nir = pytest.importorskip("nir")

from sc_neurocore.nir_bridge.node_map import (
    SCConv1dNode,
    SCConv2dNode,
    SCCubaLIFNode,
    SCCubaLINode,
    SCDelayNode,
    SCIFNode,
    SCIntegratorNode,
    SCLIFNode,
    SCLINode,
    map_node,
)
from sc_neurocore.nir_bridge.refusals import NirRefusal
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter

WITHOUT_NIR = """
import importlib.util, json
try:
    import sc_neurocore.nir_bridge.node_map
except ImportError as error:
    reason = str(error)
else:
    reason = "imported"
print(json.dumps({"installed": importlib.util.find_spec("nir") is not None, "reason": reason}))
"""


def _two(value: float) -> np.ndarray[Any, Any]:
    """Return one parameter for two channels."""
    return np.full(2, value)


def _stateful_nodes() -> dict[str, Any]:
    """Return one NIR node of every kind that carries state from step to step."""
    membrane = {"r": _two(1.0), "v_leak": _two(0.0)}
    spiking = {**membrane, "v_threshold": _two(1.0), "v_reset": _two(0.0)}
    synapse = {"tau_syn": _two(2.0), "tau_mem": _two(4.0), "w_in": _two(1.0)}
    return {
        "lif": nir.LIF(tau=_two(4.0), **spiking),
        "if": nir.IF(r=_two(1.0), v_threshold=_two(5.0), v_reset=_two(0.0)),
        "li": nir.LI(tau=_two(4.0), **membrane),
        "integrator": nir.I(r=_two(1.0)),
        "delay": nir.Delay(delay=np.array([1.0, 3.0])),
        "cuba_lif": nir.CubaLIF(**synapse, **spiking),
        "cuba_li": nir.CubaLI(**synapse, **membrane),
    }


@pytest.mark.parametrize("kind", sorted(_stateful_nodes()))
def test_a_node_built_from_the_fields_of_another_goes_on_from_its_state(kind: str) -> None:
    """A state that the caller hands over is kept, not replaced by the initial one."""
    drive = np.array([2.0, 2.0])
    running = map_node(kind, _stateful_nodes()[kind])
    for _ in range(2):
        running.forward(drive)
    resumed = replace(deepcopy(running))
    fresh = map_node(kind, _stateful_nodes()[kind])

    expected = [running.forward(drive).tolist() for _ in range(4)]
    assert [resumed.forward(drive).tolist() for _ in range(4)] == expected
    assert [fresh.forward(drive).tolist() for _ in range(4)] != expected


def test_parameters_that_have_one_value_per_channel_are_not_spread() -> None:
    """Only the parameters with one value follow the width of the input."""
    one, none = np.array([1.0]), np.array([0.0])
    thresholds, gains = np.array([0.5, 1.0, 2.0]), np.array([1.0, 2.0, 3.0])
    drive = np.full(3, 1.5)

    lif = SCLIFNode("lif", 1, tau=one, r=one, v_leak=none, v_threshold=thresholds, v_reset=none)
    assert lif.forward(drive).tolist() == [1.0, 1.0, 0.0]
    assert lif.v is not None and lif.v.tolist() == [0.0, 0.0, 1.5]

    integrate = SCIFNode("if", 1, r=one, v_threshold=thresholds, v_reset=none)
    assert integrate.forward(drive).tolist() == [1.0, 1.0, 0.0]
    assert integrate.v is not None and integrate.v.tolist() == [0.0, 0.0, 1.5]

    leaky = SCLINode("li", 1, tau=one, r=gains, v_leak=none)
    assert leaky.forward(drive).tolist() == [1.5, 3.0, 4.5]

    cuba_lif = SCCubaLIFNode(
        "cuba_lif",
        1,
        tau_syn=one,
        tau_mem=one,
        r=one,
        v_leak=none,
        v_threshold=np.array([2.0]),
        v_reset=none,
        w_in=gains,
    )
    assert cuba_lif.forward(drive).tolist() == [0.0, 1.0, 1.0]
    assert cuba_lif.v is not None and cuba_lif.v.tolist() == [1.5, 0.0, 0.0]

    cuba_li = SCCubaLINode("cuba_li", 1, tau_syn=one, tau_mem=one, r=one, v_leak=none, w_in=gains)
    assert cuba_li.forward(drive).tolist() == [1.5, 3.0, 4.5]


def test_a_node_without_its_state_refuses_a_step() -> None:
    """A membrane that somebody took away is an error, not a silent restart from zero."""
    integrate = map_node("if", nir.IF(r=np.ones(1), v_threshold=np.ones(1)))
    integrate.v = None
    with pytest.raises(RuntimeError, match="^IF state was not initialised$"):
        integrate.forward(np.ones(1))

    pure = map_node("integrator", nir.I(r=np.ones(3)))
    assert isinstance(pure, SCIntegratorNode)
    assert pure.n_neurons == 3
    pure.v = None
    with pytest.raises(RuntimeError, match="^integrator state was not initialised$"):
        pure.forward(np.ones(3))


def test_a_channel_without_delay_passes_its_input_in_the_same_step() -> None:
    """Delays count per channel, and zero steps mean that nothing is kept."""
    delay = map_node("delay", nir.Delay(delay=np.array([0.0, 2.0])))
    steps = [delay.forward(np.array([value, value])).tolist() for value in (1.0, 2.0, 3.0)]
    assert steps == [[1.0, 0.0], [2.0, 0.0], [3.0, 1.0]]


@given(
    delays=st.lists(st.integers(0, 6), min_size=1, max_size=5),
    steps=st.integers(1, 12),
    seed=st.integers(0, 2**32 - 1),
)
def test_every_channel_returns_what_it_received_its_delay_ago(
    delays: list[int], steps: int, seed: int
) -> None:
    """Before that the output is zero, and a reset starts from there again."""
    drive = np.random.default_rng(seed).normal(size=(steps, len(delays)))
    delay = map_node("delay", nir.Delay(delay=np.array(delays, dtype=float)))
    expected = [
        [
            drive[step - late, channel] if step >= late else 0.0
            for channel, late in enumerate(delays)
        ]
        for step in range(steps)
    ]
    for _ in range(2):
        assert [delay.forward(row).tolist() for row in drive] == expected
        delay.reset()


def test_a_delay_takes_memory_for_the_steps_that_ran_and_not_for_its_length() -> None:
    """A delay of a million steps costs no more than one of a few while nothing ran."""
    tracemalloc.start()
    try:
        delay = map_node("delay", nir.Delay(delay=np.array([1e6, 3.0])))
        outputs = [delay.forward(np.ones(2)).tolist() for _ in range(4)]
        delay.reset()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert outputs == [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 1.0]]
    assert peak < 1_000_000


def test_a_delay_of_many_channels_takes_room_for_their_history_when_it_runs() -> None:
    """A network that is only read costs the size of its delays and a place per channel."""
    many = nir.Delay(delay=np.full(100_000, 2.0))
    tracemalloc.start()
    try:
        delay = map_node("delay", many)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert delay.forward(np.ones(100_000)).tolist() == [0.0] * 100_000
    assert peak < 100 * many.delay.size


@pytest.mark.parametrize("steps", [np.array([0.0, 2.0]), np.array([0, 2], np.uint8), [0, 2]])
def test_a_delay_node_takes_whole_steps_of_any_number_type(steps: Any) -> None:
    """The first channel answers at once and the second one two steps later."""
    node = SCDelayNode("dly", steps)
    assert node.delay_steps.dtype == np.int64
    drive = [np.array([value, value]) for value in (1.0, 2.0, 3.0)]
    assert [node.forward(x).tolist() for x in drive] == [[1.0, 0.0], [2.0, 0.0], [3.0, 1.0]]


@pytest.mark.parametrize(
    ("steps", "reason"),
    [
        (1.7, "be whole numbers of steps, got 1.7"),
        (np.nan, "be whole numbers of steps, got nan"),
        (np.inf, "be whole numbers of steps, got inf"),
        (-1, "not be negative, got -1"),
    ],
)
def test_a_delay_node_refuses_other_delays_by_its_name(steps: float, reason: str) -> None:
    """A delay of 1.7 steps held a value back for one step, and a negative one for none."""
    with pytest.raises(NirRefusal, match=rf"^Delay node 'dly': delay_steps must {reason}"):
        SCDelayNode("dly", np.array([3, steps]))


@pytest.mark.parametrize(("kind", "area"), [("SumPool2d", 1.0), ("AvgPool2d", 4.0)])
def test_a_pool_pads_an_image_and_leaves_a_plain_vector_alone(kind: str, area: float) -> None:
    """One image without a channel axis is one channel; a vector has nothing to pool."""
    geometry = {name: np.array([2, 2]) for name in ("kernel_size", "stride")}
    pool = map_node("pool", getattr(nir, kind)(**geometry, padding=np.array([1, 1])))
    image = np.array([[1.0, 2.0], [3.0, 4.0]])

    # Every padded window of two by two holds exactly one pixel of the image.
    assert pool.forward(image).tolist() == (image / area).tolist()
    assert (pool.forward(np.array([3.0, 5.0])) * area).tolist() == [3.0, 5.0]


@pytest.mark.parametrize(
    ("declared", "reason"),
    [
        (np.array([1, -2, 4]), "contains negative dimensions"),
        (np.array([], dtype=np.int64), r"must be rank 3, got \(\)"),
        (np.array([4, 4]), r"must be rank 3, got \(4, 4\)"),
    ],
)
def test_a_pool_refuses_a_declared_shape_that_no_image_has(
    declared: np.ndarray[Any, Any], reason: str
) -> None:
    """A shape in the file is checked before anything is computed with it."""
    window = np.array([2, 2])
    node = nir.SumPool2d(kernel_size=window, stride=window, padding=np.array([0, 0]))
    node.input_type = {"input": declared}
    with pytest.raises(ValueError, match=reason):
        map_node("pool", node)


def test_a_pool_that_declares_no_types_keeps_its_shapes_open() -> None:
    """NIR 1.0 pools carry no types at all; the bridge reads that as an unknown shape."""
    window = np.array([2, 2])
    node = nir.SumPool2d(kernel_size=window, stride=window, padding=np.array([0, 0]))
    node.input_type = None
    pool = map_node("pool", node)
    assert pool.input_shape is None
    assert pool.output_shape is None


def _conv1d(**changes: Any) -> Any:
    """Return a one-dimensional NIR convolution without a declared input length."""
    settings: dict[str, Any] = {
        "input_shape": None,
        "weight": np.array([[[1.0, 10.0]]]),
        "stride": 1,
        "padding": 0,
        "dilation": 1,
        "groups": 1,
        "bias": np.array([0.5]),
    }
    return nir.Conv1d(**{**settings, **changes})


@pytest.mark.parametrize(
    ("stride", "reason"),
    [
        (True, "stride must be a single integer"),
        (1.5, "stride must be a single integer"),
        (np.array([1, 2]), "stride must be a single integer"),
        (0, "stride must be at least 1"),
    ],
)
def test_a_convolution_refuses_a_step_that_is_no_positive_integer(
    stride: object, reason: str
) -> None:
    """A fractional or missing step is refused instead of being cut to an integer."""
    with pytest.raises(ValueError, match=reason):
        map_node("conv", _conv1d(stride=stride))


def test_a_convolution_takes_one_channel_without_its_axis() -> None:
    """A plain signal and a plain image are read as one channel."""
    line = map_node("conv", _conv1d())
    # y[l] = 1 * x[l] + 10 * x[l + 1] + 0.5
    assert line.forward(np.array([1.0, 2.0, 3.0])).tolist() == [21.5, 32.5]

    plane = map_node(
        "conv",
        nir.Conv2d(
            input_shape=None,
            weight=np.array([[[[1.0, 10.0]]]]),
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=np.array([0.5]),
        ),
    )
    assert plane.input_shape is None
    assert plane.output_shape is None
    image = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert plane.forward(image).tolist() == [[21.5, 32.5], [54.5, 65.5]]


def test_a_convolution_refuses_an_output_shape_that_its_kernel_does_not_give() -> None:
    """The declared output of a file must agree with its kernel, padding and stride."""
    node = nir.Conv2d(
        input_shape=(4, 6),
        weight=np.ones((1, 1, 3, 3)),
        stride=1,
        padding=0,
        dilation=1,
        groups=1,
        bias=np.zeros(1),
    )
    assert map_node("conv", node).output_shape == (1, 2, 4)
    node.output_type = {"output": np.array([1, 4, 2])}
    with pytest.raises(ValueError, match="^Conv2d output shape conflicts with its kernel geometry"):
        map_node("conv", node)


def test_a_kernel_that_reaches_past_the_edge_reads_nothing_there() -> None:
    """Samples outside the signal add nothing; the last ones never come in at the front."""
    # A kernel laid out backwards starts before the signal and ends after it:
    # y[l] = 10 * x[l] + 1 * x[l - 1], with nothing outside 0..2.
    line = SCConv1dNode(
        "conv",
        weight=np.array([[[10.0, 1.0]]]),
        bias=np.zeros(1),
        stride=1,
        padding=0,
        dilation=-1,
        groups=1,
    )
    assert line.forward(np.array([1.0, 2.0, 3.0])).tolist() == [10.0, 21.0, 32.0, 3.0]

    plane = SCConv2dNode(
        "conv",
        weight=np.array([[[[10.0], [1.0]]]]),
        bias=np.zeros(1),
        stride=(1, 1),
        padding=(0, 0),
        dilation=(-1, 1),
        groups=1,
    )
    column = np.array([[1.0, 5.0], [2.0, 6.0], [3.0, 7.0]])
    assert plane.forward(column).tolist() == [
        [10.0, 50.0],
        [21.0, 65.0],
        [32.0, 76.0],
        [3.0, 7.0],
    ]


def test_a_node_kind_without_a_mapping_is_named() -> None:
    """A graph inside a graph has no factory of its own; the message says which node it is."""
    inner = nir.NIRGraph(
        nodes={
            "input": nir.Input(input_type={"input": np.array([1])}),
            "output": nir.Output(output_type={"output": np.array([1])}),
        },
        edges=[("input", "output")],
    )
    reason = r"^NIR node type NIRGraph not yet supported \(node: 'inner'\)$"
    with pytest.raises(NotImplementedError, match=reason):
        map_node("inner", inner)


def test_the_module_names_the_missing_package(tmp_path: Path) -> None:
    """An interpreter in which NIR was never installed is told what to install."""
    python = reduced_interpreter(tmp_path / "plain", withheld=["nir"])
    answer = run_in_reduced_interpreter(python, WITHOUT_NIR)
    assert answer == {"installed": False, "reason": "pip install nir"}
