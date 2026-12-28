# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for SCLearningLayer initialization, learning, and

"""Tests for SCLearningLayer initialization, learning, and bounds."""

import os
import time

import numpy as np
import pytest

from sc_neurocore.layers.sc_learning_layer import SCLearningLayer
from tests.performance_guard import assert_load_tolerant_throughput


def _perf_enabled() -> bool:
    return os.environ.get("SC_NEUROCORE_PERF") == "1"


def _make_layer(**overrides) -> SCLearningLayer:
    params = dict(
        n_inputs=3, n_neurons=2, w_min=0.0, w_max=1.0, learning_rate=0.1, length=32, base_seed=7
    )
    params.update(overrides)
    return SCLearningLayer(**params)


def test_learning_layer_init_counts():
    """Neuron, synapse, and recorder counts should match sizes."""
    layer = _make_layer(n_inputs=4, n_neurons=3)
    assert len(layer.neurons) == 3
    assert len(layer.recorders) == 3
    assert len(layer.synapses) == 3
    assert len(layer.synapses[0]) == 4


def test_learning_layer_weights_shape():
    """get_weights returns (n_neurons, n_inputs)."""
    layer = _make_layer(n_inputs=5, n_neurons=2)
    weights = layer.get_weights()
    assert weights.shape == (2, 5)


def test_learning_layer_weights_within_bounds():
    """Initial weights lie within [w_min, w_max]."""
    layer = _make_layer(w_min=0.2, w_max=0.8)
    weights = layer.get_weights()
    assert np.all(weights >= 0.2)
    assert np.all(weights <= 0.8)


def test_learning_layer_run_epoch_shape():
    """run_epoch returns spike matrix with correct shape."""
    layer = _make_layer(n_inputs=2, n_neurons=3, length=16)
    spikes = layer.run_epoch([0.2, 0.8])
    assert spikes.shape == (3, 16)


def test_learning_layer_recorders_length_after_epoch():
    """Recorder length should equal epoch length after run."""
    layer = _make_layer(n_inputs=2, n_neurons=1, length=12)
    _ = layer.run_epoch([0.4, 0.6])
    assert len(layer.recorders[0].spikes) == 12


def test_learning_layer_learning_rate_zero_no_weight_change():
    """With learning_rate=0, weights should remain constant."""
    layer = _make_layer(learning_rate=0.0)
    before = layer.get_weights()
    layer.run_epoch([0.5, 0.5, 0.5])
    np.testing.assert_array_equal(layer.get_weights(), before)


@pytest.mark.parametrize("rate", [1e-5, 1e-4])
def test_the_drift_of_a_weight_is_linear_in_the_learning_rate(rate):
    """Each step with an input bit moves the weight by the rate, or by the depression share."""
    layer = _make_layer(w_min=-1.0, w_max=3.0, learning_rate=rate, ltd_ratio=0.25, length=200)
    before = layer.get_weights()
    spikes = layer.run_epoch([1.0, 1.0, 0.0]).sum(axis=1)
    expected = rate * 4.0 * (spikes - 0.25 * (200 - spikes))
    moved = layer.get_weights() - before
    np.testing.assert_allclose(moved[:, :2], np.column_stack([expected, expected]), atol=1e-12)
    np.testing.assert_array_equal(moved[:, 2], 0.0)


@pytest.mark.parametrize("seed", [0, 7])
def test_a_seed_fixes_the_whole_run_without_the_global_generator(seed):
    """Weights and spikes repeat for a seed, 0 included, and NumPy's generator stays untouched."""
    runs = []
    for global_seed in (1, 2):
        np.random.seed(global_seed)
        untouched = np.random.get_state()[1].copy()
        layer = _make_layer(base_seed=seed)
        start = layer.get_weights()
        spikes = layer.run_epoch([0.2, 0.5, 0.8])
        np.testing.assert_array_equal(np.random.get_state()[1], untouched)
        runs.append((start, spikes, layer.get_weights()))
    for first, second in zip(*runs, strict=True):
        np.testing.assert_array_equal(first, second)
    other = _make_layer(base_seed=seed + 1).get_weights()
    assert not np.array_equal(other, runs[0][0])


def test_layers_without_a_seed_differ():
    """No seed means fresh weights, also after the same global seed."""
    weights = []
    for _ in range(2):
        np.random.seed(0)
        weights.append(_make_layer(base_seed=None).get_weights())
    assert not np.array_equal(*weights)


def test_learning_layer_zero_inputs_supported():
    """Zero-input layer should run without error and produce shape."""
    layer = _make_layer(n_inputs=0, n_neurons=1, length=8)
    spikes = layer.run_epoch([])
    assert spikes.shape == (1, 8)


def test_learning_layer_weights_float_dtype():
    """get_weights returns a floating array."""
    layer = _make_layer()
    weights = layer.get_weights()
    assert np.issubdtype(weights.dtype, np.floating)


@pytest.mark.skipif(not _perf_enabled(), reason="Set SC_NEUROCORE_PERF=1 to enable perf checks.")
def test_learning_layer_perf_small():
    """Benchmark a short learning epoch for performance sanity."""
    layer = _make_layer(n_inputs=4, n_neurons=4, length=64)
    start = time.perf_counter()
    _ = layer.run_epoch([0.2, 0.4, 0.6, 0.8])
    elapsed = time.perf_counter() - start
    assert_load_tolerant_throughput(
        label="SC learning-layer run",
        observed_per_second=1.0 / elapsed,
        strict_minimum_per_second=1.0 / 3.0,
    )
