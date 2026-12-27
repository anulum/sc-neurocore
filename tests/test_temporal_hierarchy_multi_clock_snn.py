# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestMultiClockSNN from former test_temporal_hierarchy.py

"""The network whose layers run on clocks of their own."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from sc_neurocore.temporal_hierarchy import HetSynLayer, MultiClockSNN


def _relay(threshold: float = 1.0) -> HetSynLayer:
    """Return one neuron with the weight 1 that has forgotten everything after a step."""
    layer = HetSynLayer(n_inputs=1, n_neurons=1, threshold=threshold)
    layer.W[:] = 1.0
    layer.tau[:] = layer.tau_reset = 0.02
    return layer


def _spikes_at(steps: list[int], length: int) -> npt.NDArray[np.float64]:
    """Return an input of one channel with a spike at each of the steps."""
    train = np.zeros((length, 1))
    train[steps] = 1.0
    return train


def test_a_slow_layer_gets_every_spike_of_a_fast_one() -> None:
    """Three spikes between two updates arrive as three, also when the last one was long ago."""
    slow = _relay(threshold=3.0)
    net = MultiClockSNN([_relay(), slow], ["fast", "slow"], clock_intervals=[1, 10])
    outputs = net.run(_spikes_at([0, 2, 5, 11, 13], 20))
    np.testing.assert_array_equal(outputs[:9], np.zeros((9, 1)))
    np.testing.assert_array_equal(outputs[9:19], np.ones((10, 1)))
    assert outputs[19] == 0.0
    # Two more spikes, and the reset of 3 that follows the output spike.
    assert slow.v[0] == pytest.approx(2.0 - 3.0)


def test_a_fast_layer_gets_a_spike_of_a_slow_one_once() -> None:
    """The slow output is held for the reader, but the next layer sees one spike and goes on."""
    fast = _relay()
    net = MultiClockSNN([_relay(), fast], ["slow", "fast"], clock_intervals=[4, 1])
    outputs = net.run(_spikes_at([1], 12))
    np.testing.assert_array_equal(np.flatnonzero(outputs), [3])
    assert fast.v[0] == pytest.approx(0.0, abs=1e-12)


def test_a_slow_layer_sees_the_whole_time_since_its_last_update() -> None:
    """Its currents decay over ten steps of 0.5 ms and not over one."""
    layer = HetSynLayer(n_inputs=1, n_neurons=1)
    layer.W[:] = 0.5
    layer.tau[:] = 20.0
    net = MultiClockSNN([layer], ["slow"], clock_intervals=[10])
    net.run(_spikes_at([0], 20), dt=0.5)
    assert layer.v[0] == pytest.approx(0.5 * np.exp(-5.0 / 20.0))


def test_equal_clocks_pass_every_output_on_at_once() -> None:
    """Without intervals the network is its layers one after the other, and a run starts afresh."""
    first, second = (HetSynLayer(n, m, threshold=0.4, seed=n) for n, m in ((6, 8), (8, 3)))
    net = MultiClockSNN([first, second], ["first", "second"])
    assert net.clock_intervals == [1, 1]
    inputs = np.random.default_rng(5).random((50, 6))
    outputs = net.run(inputs)
    np.testing.assert_array_equal(net.run(inputs), outputs)
    first.reset()
    second.reset()
    np.testing.assert_array_equal([second.step(first.step(x)) for x in inputs], outputs)
    assert outputs.any()


@pytest.mark.parametrize(
    ("layers", "names", "intervals", "message"),
    [
        (0, [], None, "there must be one"),
        (2, ["only one"], None, "every layer needs a name"),
        (2, ["a", "b"], [1], "every layer needs a name"),
        (1, ["a"], [0], "at least 1"),
    ],
)
def test_a_network_that_cannot_run_is_refused(
    layers: int, names: list[str], intervals: list[int] | None, message: str
) -> None:
    """Layers without a clock were left out in silence before."""
    with pytest.raises(ValueError, match=message):
        MultiClockSNN([_relay() for _ in range(layers)], names, intervals)
