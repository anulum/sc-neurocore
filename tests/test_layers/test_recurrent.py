# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for SCRecurrentLayer state updates and initialization

"""Tests for SCRecurrentLayer state updates and initialization."""

import os
import time

import numpy as np
import pytest

from sc_neurocore.layers.recurrent import SCRecurrentLayer
from tests.performance_guard import assert_load_tolerant_throughput


def _perf_enabled() -> bool:
    return os.environ.get("SC_NEUROCORE_PERF") == "1"


def test_recurrent_shapes() -> None:
    """W_in, W_rec, and state shapes should match configuration."""
    layer = SCRecurrentLayer(n_inputs=3, n_neurons=4, seed=0)
    assert layer.W_in.shape == (4, 3)
    assert layer.W_rec.shape == (4, 4)
    assert layer.state.shape == (4,)


def test_recurrent_step_output_shape() -> None:
    """One step returns a vector of length n_neurons."""
    layer = SCRecurrentLayer(n_inputs=2, n_neurons=3, seed=1)
    out = layer.step(np.array([0.5, 0.2]))
    assert out.shape == (3,)


def test_recurrent_zero_input_zero_state() -> None:
    """Zero input with zero state yields zero output state."""
    layer = SCRecurrentLayer(n_inputs=2, n_neurons=2, seed=2)
    out = layer.step(np.zeros(2))
    assert np.allclose(out, 0.0)


def test_recurrent_state_bounds() -> None:
    """State values should be clipped into [0,1]."""
    layer = SCRecurrentLayer(n_inputs=1, n_neurons=2, seed=3)
    out = layer.step(np.array([10.0]))
    assert np.all(out >= 0.0)
    assert np.all(out <= 1.0)


def test_seed_zero_reaches_the_neurons() -> None:
    """Seed 0 is a seed like any other: it numbers the neurons from 0."""
    seeds = {
        seed: [neuron.seed for neuron in SCRecurrentLayer(1, 3, seed=seed).neurons]
        for seed in (0, 5, None)
    }
    assert seeds == {0: [0, 1, 2], 5: [5, 6, 7], None: [None, None, None]}


def test_recurrent_reset_clears_state() -> None:
    """Reset should restore zero state."""
    layer = SCRecurrentLayer(n_inputs=1, n_neurons=2, seed=4)
    _ = layer.step(np.array([0.9]))
    layer.reset()
    assert np.allclose(layer.state, 0.0)


def test_recurrent_seed_determinism() -> None:
    """Same seed yields identical weight matrices."""
    layer_a = SCRecurrentLayer(n_inputs=2, n_neurons=2, seed=10)
    layer_b = SCRecurrentLayer(n_inputs=2, n_neurons=2, seed=10)
    assert np.allclose(layer_a.W_in, layer_b.W_in)
    assert np.allclose(layer_a.W_rec, layer_b.W_rec)


def test_recurrent_input_strength_scales_weights() -> None:
    """Input weight magnitudes are bounded by input_strength."""
    layer = SCRecurrentLayer(n_inputs=2, n_neurons=2, input_strength=0.3, seed=11)
    assert np.max(layer.W_in) <= 0.3 + 1e-9


def test_recurrent_input_size_mismatch_raises() -> None:
    """Wrong input shape should raise a ValueError from numpy dot."""
    layer = SCRecurrentLayer(n_inputs=3, n_neurons=2, seed=12)
    with pytest.raises(ValueError):
        _ = layer.step(np.array([0.1, 0.2]))


def test_recurrent_state_updates_with_input() -> None:
    """Positive input should drive a non-zero state."""
    layer = SCRecurrentLayer(n_inputs=2, n_neurons=2, seed=13)
    out = layer.step(np.array([1.0, 1.0]))
    assert np.any(out > 0.0)


def _error(layer: SCRecurrentLayer, inputs: np.ndarray, target: np.ndarray) -> float:
    """Fit a linear readout on one half and give its normalised error on the other."""
    states = np.array([layer.step(value) for value in inputs])
    design = np.column_stack([states, np.ones(len(states))])
    half = len(states) // 2
    weights = np.linalg.lstsq(design[20:half], target[20:half], rcond=1e-10)[0]
    rest = target[half:]
    return float(np.mean((design[half:] @ weights - rest) ** 2) / np.var(rest))


@pytest.mark.parametrize("neurons", [1, 40])
@pytest.mark.parametrize(("gain", "radius"), [(0.5, 0.9), (1.0, 0.3), (-0.5, 0.9)])
def test_recurrent_weights_have_the_requested_radius(
    neurons: int, gain: float, radius: float
) -> None:
    """The growth of a vector under many products gives the radius without eigenvalues."""
    layer = SCRecurrentLayer(
        n_inputs=1, n_neurons=neurons, feedback_strength=gain, spectral_radius=radius, seed=5
    )
    vector = np.ones(neurons)
    for _ in range(60):
        vector = layer.W_rec @ vector
        growth = float(np.linalg.norm(vector))
        vector = vector / growth
    assert growth == pytest.approx(abs(gain) * radius)


def test_recurrent_step_follows_its_formula() -> None:
    """Every neuron adds its inputs and the states before the step."""
    layer = SCRecurrentLayer(n_inputs=2, n_neurons=3, seed=6)
    first = layer.step(np.array([0.3, 0.6])).copy()
    second = layer.step(np.array([0.1, 0.2]))
    for i in range(3):
        drive = layer.W_in[i, 0] * 0.1 + layer.W_in[i, 1] * 0.2
        feedback = sum(layer.W_rec[i, j] * first[j] for j in range(3))
        assert second[i] == pytest.approx(min(1.0, drive + feedback))


def test_recurrent_state_forgets_its_start() -> None:
    """Two reservoirs that start apart are equal after the same input."""
    empty = SCRecurrentLayer(n_inputs=2, n_neurons=30, seed=7)
    full = SCRecurrentLayer(n_inputs=2, n_neurons=30, seed=7)
    full.state = np.ones(30)
    for value in np.random.default_rng(1).random((60, 2)) * 0.3:
        left, right = empty.step(value), full.step(value)
    np.testing.assert_allclose(left, right, atol=1e-12)
    assert left.min() > 0.0
    assert left.max() < 1.0


def test_recurrent_state_remembers_the_input_before() -> None:
    """The previous input can be read from the state only when the weights feed back."""
    inputs = np.random.default_rng(2).random((600, 1)) * 0.5
    before = np.roll(inputs[:, 0], 1)
    assert _error(SCRecurrentLayer(n_inputs=1, n_neurons=20, seed=8), inputs, before) < 0.01
    blind = SCRecurrentLayer(n_inputs=1, n_neurons=20, spectral_radius=0.0, seed=8)
    assert not blind.W_rec.any()
    assert _error(blind, inputs, before) > 0.9


def test_recurrent_refuses_a_negative_radius() -> None:
    """A spectral radius is a size."""
    with pytest.raises(ValueError, match="spectral_radius must not be negative"):
        SCRecurrentLayer(n_inputs=1, n_neurons=2, spectral_radius=-0.1)


@pytest.mark.skipif(not _perf_enabled(), reason="Set SC_NEUROCORE_PERF=1 to enable perf checks.")
def test_recurrent_perf_small() -> None:
    """Benchmark a short recurrent step sequence."""
    layer = SCRecurrentLayer(n_inputs=4, n_neurons=8, seed=14)
    start = time.perf_counter()
    for _ in range(50):
        _ = layer.step(np.ones(4))
    elapsed = time.perf_counter() - start
    assert_load_tolerant_throughput(
        label="recurrent stepping run",
        observed_per_second=1.0 / elapsed,
        strict_minimum_per_second=1.0 / 3.0,
    )


def test_sampled_steps_scatter_about_the_rates_as_bitstreams_do() -> None:
    """The mean is that of the rates, and the variance p (1 - p) / length of every stream."""
    inputs, state = np.array([0.2, 0.7]), np.array([0.1, 0.5, 0.9])
    exact = SCRecurrentLayer(2, 3, seed=21)
    exact.state = state
    expected = exact.step(inputs)
    for length in (32, 512):
        layer = SCRecurrentLayer(2, 3, length=length, seed=21, sampled=True)
        draws = []
        for _ in range(4000):
            layer.state = state
            draws.append(layer.step(inputs))
        variance = (layer.W_in**2 @ (inputs * (1 - inputs))) + layer.W_rec**2 @ (
            state * (1 - state)
        )
        np.testing.assert_allclose(np.var(draws, axis=0), variance / length, rtol=0.12)
        tolerance = 5.0 * float(np.sqrt(variance.max() / length / 4000))
        np.testing.assert_allclose(np.mean(draws, axis=0), expected, atol=tolerance)


def test_sampled_runs_repeat_with_their_seed() -> None:
    """Two layers of one seed agree, two of another do not, and no two streams are alike."""
    drive = np.linspace(0.0, 1.0, 20)

    def run(seed: int) -> np.ndarray:
        """Give the states of a run."""
        layer = SCRecurrentLayer(1, 4, length=64, seed=seed, sampled=True)
        return np.array([layer.step(np.array([value])) for value in drive])

    np.testing.assert_array_equal(run(3), run(3))
    assert not np.array_equal(run(3), run(4))
    layer = SCRecurrentLayer(2, 2, length=64, seed=3, sampled=True)
    streams = [tuple(e.encode(0.5)) for e in layer.input_encoders + layer.state_encoders]
    assert len(set(streams)) == 4


@pytest.mark.parametrize("value", [-0.1, 1.1])
def test_a_sampled_layer_refuses_what_no_bitstream_carries(value: float) -> None:
    """The encoder would clamp the value; the layer raises and keeps its state."""
    layer = SCRecurrentLayer(1, 2, seed=1, sampled=True)
    layer.step(np.array([0.5]))
    before = layer.state.copy()
    with pytest.raises(ValueError, match="within"):
        layer.step(np.array([value]))
    np.testing.assert_array_equal(layer.state, before)
