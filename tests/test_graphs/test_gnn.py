# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for StochasticGraphLayer message passing

"""Tests for StochasticGraphLayer message passing."""

import math
import os
import time

import numpy as np
import pytest

from sc_neurocore.graphs.gnn import StochasticGraphLayer
from tests.performance_guard import assert_load_tolerant_throughput


def _perf_enabled() -> bool:
    return os.environ.get("SC_NEUROCORE_PERF") == "1"


def test_gnn_init_weights_shape() -> None:
    """Weights should be (n_features, n_features)."""
    np.random.seed(0)
    adj = np.eye(3)
    layer = StochasticGraphLayer(adj, n_features=4)
    assert layer.weights.shape == (4, 4)


def test_gnn_forward_shape() -> None:
    """Forward should return (N, n_features)."""
    adj = np.eye(2)
    layer = StochasticGraphLayer(adj, n_features=3)
    feats = np.ones((2, 3))
    out = layer.forward(feats)
    assert out.shape == (2, 3)


def test_gnn_zero_adj_returns_zero() -> None:
    """Zero adjacency should yield zero output."""
    adj = np.zeros((2, 2))
    layer = StochasticGraphLayer(adj, n_features=2)
    feats = np.random.random((2, 2))
    out = layer.forward(feats)
    assert np.allclose(out, 0.0)


def test_gnn_output_bounds() -> None:
    """Tanh output should be in [-1,1]."""
    adj = np.eye(3)
    layer = StochasticGraphLayer(adj, n_features=2)
    feats = np.random.random((3, 2))
    out = layer.forward(feats)
    assert np.all(out >= -1.0)
    assert np.all(out <= 1.0)


def test_gnn_isolated_node_safe() -> None:
    """Isolated nodes should not cause division by zero."""
    adj = np.array([[0, 0], [1, 0]], dtype=float)
    layer = StochasticGraphLayer(adj, n_features=2)
    feats = np.ones((2, 2))
    out = layer.forward(feats)
    assert np.all(np.isfinite(out))


def test_gnn_identity_adj_with_identity_weights() -> None:
    """Identity adjacency with identity weights should preserve features (tanh)."""
    adj = np.eye(2)
    layer = StochasticGraphLayer(adj, n_features=2)
    layer.weights = np.eye(2)
    feats = np.array([[0.1, 0.2], [0.3, 0.4]])
    out = layer.forward(feats)
    assert np.allclose(out, np.tanh(feats))


def test_gnn_determinism_with_seed() -> None:
    """Numpy seed should make weights deterministic."""
    np.random.seed(42)
    layer_a = StochasticGraphLayer(np.eye(2), n_features=2)
    np.random.seed(42)
    layer_b = StochasticGraphLayer(np.eye(2), n_features=2)
    assert np.allclose(layer_a.weights, layer_b.weights)


@pytest.mark.parametrize("shape", [(3, 2), (2, 3), (2,), (1, 2, 2)])
def test_gnn_input_shape_mismatch_raises(shape: tuple[int, ...]) -> None:
    """Features of another shape are refused, also where NumPy could stretch them."""
    layer = StochasticGraphLayer(np.eye(2), n_features=2)
    with pytest.raises(ValueError, match=r"node_features must have shape \(2, 2\), got"):
        layer.forward(np.ones(shape))


def test_gnn_degree_normalization_effect() -> None:
    """Degree normalization should scale aggregated features."""
    adj = np.array([[0, 1], [1, 1]], dtype=float)
    layer = StochasticGraphLayer(adj, n_features=1)
    layer.weights = np.ones((1, 1))
    feats = np.ones((2, 1))
    out = layer.forward(feats)
    assert out[1, 0] >= out[0, 0]


def test_gnn_mean_of_neighbours_node_by_node() -> None:
    """Each node takes the weighted mean over its own edges only."""
    np.random.seed(1)
    adj = np.array([[0.0, 1.0, 3.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    layer = StochasticGraphLayer(adj, n_features=2)
    x = np.array([[0.1, 0.9], [0.4, 0.2], [0.8, 0.6]])
    means = np.array([(x[1] + 3.0 * x[2]) / 4.0, x[0], [0.0, 0.0]])
    out = layer.forward(x)
    for node in range(3):
        for feature in range(2):
            total = sum(means[node, k] * layer.weights[k, feature] for k in range(2))
            assert out[node, feature] == pytest.approx(math.tanh(total))


def test_gnn_takes_whole_numbers() -> None:
    """One-hot features and a binary matrix need no conversion by the caller."""
    adj = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    layer = StochasticGraphLayer(adj, n_features=3)
    features = np.eye(3, dtype=np.int64)
    expected = layer.forward(features.astype(np.float64))
    np.testing.assert_array_equal(layer.forward(features), expected)
    assert adj.tolist() == [[0, 1, 1], [1, 0, 0], [1, 0, 0]]


@pytest.mark.parametrize(
    ("kind", "value"), [(np.uint8, 200), (np.int8, 100), (np.float16, 60_000), (np.bool_, True)]
)
def test_gnn_means_do_not_depend_on_the_number_type(kind: type[np.generic], value: float) -> None:
    """Two neighbours with the same feature have it as their mean, however few bits hold it."""
    adj = np.array([[0, 1, 1], [1, 0, 0], [1, 0, 0]], dtype=kind)
    layer = StochasticGraphLayer(adj, n_features=1)
    layer.weights = np.array([[1e-5]])
    out = layer.forward(np.full((3, 1), value, dtype=kind))
    np.testing.assert_allclose(out, np.tanh(float(np.array(value, dtype=kind)) * 1e-5))


@pytest.mark.skipif(not _perf_enabled(), reason="Set SC_NEUROCORE_PERF=1 to enable perf checks.")
def test_gnn_perf_small() -> None:
    """Benchmark a small graph forward pass."""
    adj = np.eye(50)
    layer = StochasticGraphLayer(adj, n_features=8)
    feats = np.random.random((50, 8))
    start = time.perf_counter()
    _ = layer.forward(feats)
    elapsed = time.perf_counter() - start
    assert_load_tolerant_throughput(
        label="GNN forward run", observed_per_second=1.0 / elapsed, strict_minimum_per_second=0.5
    )
