# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for JAX Layer

"""The dense layer on JAX: its arguments, its weights and its steps."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sc_neurocore.accel.jax_backend import to_jax, to_host
from sc_neurocore.export.onnx_exporter import SCOnnxExporter
from sc_neurocore.layers.jax_dense_layer import JaxSCDenseLayer
from sc_neurocore.neurons.stochastic_lif import StochasticLIFNeuron


def test_jax_dense_layer_init() -> None:
    """Every neuron starts at rest."""
    layer = JaxSCDenseLayer(n_neurons=10, n_inputs=5, seed=42)
    assert layer.v.shape == (10,)
    assert np.all(to_host(layer.v) == 0.0)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_neurons": 0, "n_inputs": 5}, "n_neurons"),
        ({"n_neurons": 4, "n_inputs": 0}, "n_inputs"),
        ({"n_neurons": 4, "n_inputs": 2, "bitstream_length": 0}, "bitstream_length"),
        ({"n_neurons": 4, "n_inputs": 2, "dt_ms": 0.0}, "dt_ms"),
        ({"n_neurons": 4, "n_inputs": 2, "neuron_params": {"tau_mem": 0.0}}, "tau_mem"),
        ({"n_neurons": 4, "n_inputs": 2, "neuron_params": {"noise_std": -0.1}}, "noise_std"),
        ({"n_neurons": 4, "n_inputs": 2, "neuron_params": {"v_threshold": np.nan}}, "v_threshold"),
    ],
)
def test_jax_dense_layer_rejects_invalid_configuration(kwargs: dict[str, Any], match: str) -> None:
    """The refusal names the argument that is out of its range."""
    with pytest.raises(ValueError, match=match):
        JaxSCDenseLayer(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n_neurons": 4, "n_inputs": 2, "neuron_params": {"threshold": 1.0}}, "neuron_params"),
        ({"n_neurons": 4, "n_inputs": 2, "seed": -1}, "seed"),
        ({"n_neurons": 4, "n_inputs": 2, "seed": True}, "seed"),
        ({"n_neurons": 4, "n_inputs": 2, "seed": 2**32}, "seed"),
    ],
)
def test_jax_dense_layer_rejects_unknown_params_and_invalid_seed(
    kwargs: dict[str, Any], match: str
) -> None:
    """A misspelt parameter is not ignored, and a seed fits the generator of JAX."""
    with pytest.raises(ValueError, match=match):
        JaxSCDenseLayer(**kwargs)


def test_jax_dense_layer_preserves_zero_seed_reproducibly() -> None:
    """Zero is a seed like any other."""
    layer_a = JaxSCDenseLayer(n_neurons=4, n_inputs=2, seed=0)
    layer_b = JaxSCDenseLayer(n_neurons=4, n_inputs=2, seed=0)
    current = np.array([1.2, 0.1, 1.2, 0.1], dtype=np.float32)

    assert np.array_equal(to_host(layer_a.step(current)), to_host(layer_b.step(current)))


def test_jax_dense_layers_without_a_seed_differ() -> None:
    """Each one draws its own weights and noise, as the other layers do."""
    first, second = (JaxSCDenseLayer(n_neurons=6, n_inputs=4) for _ in range(2))
    assert first.seed is None
    for layer in (first, second):
        layer.step(np.zeros(6))
    assert not np.any(to_host(first.weights) == to_host(second.weights))
    assert not np.any(to_host(first.v) == to_host(second.v))


def test_jax_dense_layer_draws_weights_and_noise_from_keys_of_their_own() -> None:
    """The seed is split once: one key draws the weights, the other one only the noise."""
    weights_key, noise_key = jax.random.split(jax.random.PRNGKey(7))
    layer = JaxSCDenseLayer(n_neurons=3, n_inputs=2, neuron_params={"noise_std": 0.5}, seed=7)

    assert np.array_equal(
        to_host(layer.weights), to_host(jax.random.normal(weights_key, (3, 2)) * 0.1)
    )
    layer.step(np.zeros(3, dtype=np.float32))
    _, first = jax.random.split(noise_key)
    assert np.allclose(to_host(layer.v), to_host(jax.random.normal(first, (3,)) * 0.5), rtol=1e-6)


def test_jax_dense_layer_projects_input_vector_through_dense_weights() -> None:
    """Two inputs reach four neurons through the weights."""
    weights = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.1],
            [1.0, 0.0],
            [0.0, 0.1],
        ],
        dtype=np.float32,
    )
    layer = JaxSCDenseLayer(n_neurons=4, n_inputs=2, weights=weights, seed=123)

    spikes = to_host(layer.step(np.array([2.0, 0.0], dtype=np.float32)))

    assert np.array_equal(spikes, np.array([1, 0, 1, 0], dtype=np.uint8))


@pytest.mark.parametrize(
    ("weights", "match"),
    [
        (np.ones((3, 2), dtype=np.float32), "weights"),
        (np.ones((4, 3), dtype=np.float32), "weights"),
        (np.ones((4, 2), dtype=np.int64), "floating-point"),
        (np.array([[np.nan, 0.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32), "finite"),
    ],
)
def test_jax_dense_layer_rejects_invalid_dense_weights(weights: Any, match: str) -> None:
    """The weights have one row for each neuron and one column for each input."""
    with pytest.raises(ValueError, match=match):
        JaxSCDenseLayer(n_neurons=4, n_inputs=2, weights=weights)


def test_jax_dense_layer_step() -> None:
    """A vector with one value for each neuron is its current."""
    layer = JaxSCDenseLayer(n_neurons=4, n_inputs=2, seed=123)

    # Apply high current to force spikes
    I_t = to_jax(np.array([2.0, 0.0, 2.0, 0.0], dtype=np.float32))

    spikes = layer.step(I_t)
    spikes_np = to_host(spikes)

    assert spikes_np.shape == (4,)
    # Neurons 0 and 2 should have spiked or be close to it
    # Given threshold 1.0 and current 2.0, they should spike
    assert spikes_np[0] == 1
    assert spikes_np[2] == 1
    assert spikes_np[1] == 0
    assert spikes_np[3] == 0


@pytest.mark.parametrize(
    ("current", "match"),
    [
        (np.array([1.0, 0.0, 1.0], dtype=np.float32), "shape"),
        (np.array([1, 0, 1, 0], dtype=np.int64), "floating-point"),
        (np.array([1.0, np.nan, 1.0, 0.0], dtype=np.float32), "finite"),
        (np.zeros((1, 4)), "1-D, got shape"),
        (np.zeros(0), "non-empty"),
    ],
)
def test_jax_dense_layer_step_rejects_invalid_currents(current: Any, match: str) -> None:
    """The refusal says what is wrong with the vector."""
    layer = JaxSCDenseLayer(n_neurons=4, n_inputs=2, seed=123)

    with pytest.raises(ValueError, match=match):
        layer.step(current)


def test_jax_dense_layer_with_as_many_inputs_as_neurons_does_not_guess() -> None:
    """The weights are neither left out nor applied without a word."""
    swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    values = np.array([2.0, 0.0])
    layer = JaxSCDenseLayer(2, 2, neuron_params={"noise_std": 0.0}, weights=swap)
    with pytest.raises(ValueError, match="2 inputs and 2 neurons: say with values='inputs'"):
        layer.step(values)
    with pytest.raises(ValueError, match="what currents holds"):
        layer.run(values[None])
    assert to_host(layer.step(values, values="inputs")).tolist() == [0, 1]
    assert to_host(layer.run(values[None], values="inputs")).tolist() == [[0, 1]]
    layer.reset()
    assert to_host(layer.step(values, values="currents")).tolist() == [1, 0]


def test_jax_dense_layer_takes_the_stated_kind_of_values_only() -> None:
    """A statement that does not fit the number of values is refused."""
    layer = JaxSCDenseLayer(n_neurons=4, n_inputs=2, seed=123)
    with pytest.raises(ValueError, match="I_t shape does not fit: 4 values for 2 inputs"):
        layer.step(np.zeros(4), values="inputs")
    with pytest.raises(ValueError, match="currents shape does not fit: 2 values"):
        layer.run(np.zeros((1, 2)), values="currents")
    unknown: Any = "weights"
    with pytest.raises(ValueError, match="values must be 'inputs', 'currents' or None"):
        layer.step(np.zeros(4), values=unknown)


@pytest.mark.parametrize("dt_ms", [0.1, 0.5, 1.0, 2.0])
def test_jax_dense_layer_takes_the_steps_of_the_reference_neuron(dt_ms: float) -> None:
    """Leak, input and reset follow the time of a step as in the single neuron."""
    params: dict[str, Any] = {"v_rest": 0.1, "v_reset": -0.2, "v_threshold": 0.9, "tau_mem": 8.0}
    params |= {"resistance": 1.5, "noise_std": 0.0}
    layer = JaxSCDenseLayer(3, 2, dt_ms=dt_ms, neuron_params=params, seed=1)
    neurons = [StochasticLIFNeuron(dt=dt_ms, **params) for _ in range(3)]
    fired = 0
    for currents in np.random.default_rng(5).uniform(-0.1, 0.8, (120, 3)):
        spikes = to_host(layer.step(currents))
        assert spikes.tolist() == [
            neuron.step(float(current)) for neuron, current in zip(neurons, currents, strict=True)
        ]
        np.testing.assert_allclose(to_host(layer.v), [neuron.v for neuron in neurons], atol=1e-12)
        fired += int(spikes.sum())
    assert fired > 0


def test_jax_dense_layer_noise_grows_with_the_root_of_the_time_of_a_step() -> None:
    """From rest and without input the first step is the noise alone."""
    whole, quarter = (
        JaxSCDenseLayer(50, 2, dt_ms=dt_ms, neuron_params={"noise_std": 0.02}, seed=3)
        for dt_ms in (1.0, 0.25)
    )
    for layer in (whole, quarter):
        layer.step(np.zeros(50))
    assert np.std(to_host(whole.v)) > 0.01
    np.testing.assert_allclose(to_host(quarter.v), 0.5 * to_host(whole.v), rtol=1e-12)


def test_jax_dense_layer_reset_returns_every_neuron_to_rest() -> None:
    """The voltages start again; the weights stay."""
    layer = JaxSCDenseLayer(n_neurons=4, n_inputs=2, neuron_params={"v_rest": 0.25}, seed=123)
    weights = to_host(layer.weights).copy()
    layer.step(np.array([0.5, 0.1, 0.2, 0.3]))
    assert not np.any(to_host(layer.v) == 0.25)
    layer.reset()
    assert np.array_equal(to_host(layer.v), np.full(4, 0.25))
    assert np.array_equal(to_host(layer.weights), weights)


def test_jax_dense_layer_run() -> None:
    """Only the neuron with a current spikes."""
    layer = JaxSCDenseLayer(n_neurons=2, n_inputs=2, seed=456)

    # 5 time steps
    currents = to_jax(
        np.array([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 0.0], [2.0, 0.0]], dtype=np.float32)
    )

    all_spikes = layer.run(currents, values="currents")
    all_spikes_np = to_host(all_spikes)

    assert all_spikes_np.shape == (5, 2)
    # Neuron 0 should have many spikes
    assert np.sum(all_spikes_np[:, 0]) >= 3
    # Neuron 1 should have zero spikes
    assert np.sum(all_spikes_np[:, 1]) == 0


def test_jax_dense_layer_run_projects_input_sequence_through_dense_weights() -> None:
    """Each row of a sequence goes through the weights."""
    weights = np.array(
        [
            [1.0, 0.0],
            [0.0, 0.1],
            [1.0, 0.0],
            [0.0, 0.1],
        ],
        dtype=np.float32,
    )
    layer = JaxSCDenseLayer(n_neurons=4, n_inputs=2, weights=weights, seed=123)

    all_spikes = to_host(
        layer.run(
            np.array(
                [
                    [2.0, 0.0],
                    [2.0, 0.0],
                    [0.0, 0.0],
                ],
                dtype=np.float32,
            )
        )
    )

    assert all_spikes.shape == (3, 4)
    assert np.array_equal(all_spikes[0], np.array([1, 0, 1, 0], dtype=np.uint8))


@pytest.mark.parametrize(
    ("currents", "match"),
    [
        (np.array([2.0, 0.0], dtype=np.float32), "2-D"),
        (np.zeros((0, 2), dtype=np.float32), "non-empty"),
        (np.zeros((3, 3), dtype=np.float32), "shape"),
        (np.zeros((3, 2), dtype=np.int64), "floating-point"),
        (np.array([[2.0, np.inf]], dtype=np.float32), "finite"),
    ],
)
def test_jax_dense_layer_run_rejects_invalid_currents(currents: Any, match: str) -> None:
    """The refusal says what is wrong with the sequence."""
    layer = JaxSCDenseLayer(n_neurons=2, n_inputs=2, seed=456)

    with pytest.raises(ValueError, match=match):
        layer.run(currents, values="currents")


def test_an_exported_layer_states_its_own_length(tmp_path: Path) -> None:
    """The layer calls its length ``bitstream_length``; the file had 256 for every one."""
    layer = JaxSCDenseLayer(n_neurons=2, n_inputs=3, bitstream_length=16, seed=1)
    SCOnnxExporter.export([layer], str(tmp_path / "model.json"))
    (node,) = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))["nodes"]
    assert node["attributes"]["length"] == 16
    np.testing.assert_array_equal(
        np.load(tmp_path / node["attributes"]["weights_file"]), to_host(layer.weights)
    )
