# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Weight ranges and the probabilities used by a stochastic layer

"""Check weight scaling and the probabilities that reach a real layer."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sc_neurocore.layers.vectorized_layer import VectorizedSCLayer
from sc_neurocore.utils.model_bridge import SCBridge, normalize_weights


class TestNormalizeWeights:
    """Normalising weights to the unit interval."""

    def test_basic_normalization(self) -> None:
        """Weights are scaled to [0, 1]."""
        w = np.array([0.0, 5.0, 10.0])
        result = normalize_weights(w)
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0])

    def test_negative_weights(self) -> None:
        """Negative weights are scaled to [0, 1]."""
        w = np.array([-10.0, 0.0, 10.0])
        result = normalize_weights(w)
        np.testing.assert_allclose(result, [0.0, 0.5, 1.0])

    def test_uniform_weights(self) -> None:
        """All equal weights should map to 0.5."""
        w = np.array([3.0, 3.0, 3.0])
        result = normalize_weights(w)
        np.testing.assert_allclose(result, [0.5, 0.5, 0.5])

    def test_single_element(self) -> None:
        """A single weight normalises to one half."""
        w = np.array([7.0])
        result = normalize_weights(w)
        assert result[0] == 0.5

    def test_2d_array(self) -> None:
        """A 2-D array normalises to [0, 1] and keeps its shape."""
        w = np.array([[0.0, 1.0], [2.0, 3.0]])
        result = normalize_weights(w)
        assert result.min() == 0.0
        assert result.max() == 1.0
        assert result.shape == (2, 2)


def test_signed_checkpoint_keeps_negative_and_positive_weights_in_order() -> None:
    """An eight-bit checkpoint spans 255 steps, including the step across zero."""
    original = np.array([[-128, 0, 127], [127, -1, -128]], dtype=np.int8)
    layer = VectorizedSCLayer(n_inputs=3, n_neurons=2, length=64, seed=7)
    SCBridge.load_from_state_dict({"fc.weight": original}, {"fc": layer})
    stored = SCBridge.export_to_numpy({"fc": layer})["fc.weight"]
    np.testing.assert_array_equal(stored, [[0, 128 / 255, 1], [1, 127 / 255, 0]])
    np.testing.assert_array_equal(original, [[-128, 0, 127], [127, -1, -128]])
    np.testing.assert_array_equal(layer.forward([1.0, 0.0, 0.0]), [0.0, 1.0])
    np.testing.assert_array_equal(layer.forward([0.0, 0.0, 1.0]), [1.0, 0.0])


def test_full_signed_range_keeps_one_step_above_the_minimum() -> None:
    """The distance to the second value survives a span wider than a signed integer."""
    low = -(2**63)
    high = 2**63 - 1
    weights = np.array([low, low + 1, 0, high], dtype=np.int64)
    np.testing.assert_array_equal(normalize_weights(weights), [0, 1 / (high - low), 0.5, 1])


@pytest.mark.parametrize("dtype", [np.int64, np.uint64])
def test_neighbours_at_the_integer_limit_remain_distinct(
    dtype: type[np.int64] | type[np.uint64],
) -> None:
    """Converting the three original values to doubles first would make them equal.

    Parameters
    ----------
    dtype : type[np.int64] | type[np.uint64]
        Integer format of the checkpoint.
    """
    last = int(np.iinfo(dtype).max)
    values = np.array([last - 2, last - 1, last], dtype=dtype)
    np.testing.assert_array_equal(normalize_weights(values), [0, 0.5, 1])
    np.testing.assert_array_equal(values, np.array([last - 2, last - 1, last], dtype=dtype))


def test_binary_switches_choose_which_input_contributes() -> None:
    """A Boolean checkpoint selects opposite inputs for the two neurons."""
    enabled = np.array([[True, False], [False, True]])
    layer = VectorizedSCLayer(n_inputs=2, n_neurons=2, length=64, seed=31)
    SCBridge.load_from_state_dict({"fc.weight": enabled}, {"fc": layer})
    np.testing.assert_array_equal(layer.forward([0.0, 1.0]), [0.0, 1.0])
    np.testing.assert_array_equal(layer.forward([1.0, 0.0]), [1.0, 0.0])
    np.testing.assert_array_equal(normalize_weights(np.ones((2, 1), dtype=bool)), [[0.5], [0.5]])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_finite_extremes_have_a_finite_midpoint(
    dtype: type[np.float16] | type[np.float32] | type[np.float64],
) -> None:
    """The distance between two finite weights can exceed the largest finite weight.

    Parameters
    ----------
    dtype : type[np.float16] | type[np.float32] | type[np.float64]
        Floating point precision of the original weights.
    """
    largest = np.finfo(dtype).max
    weights = np.array([-largest, -largest / 2, 0, largest], dtype=dtype)
    original = weights.copy()
    with np.errstate(over="raise", invalid="raise"):
        scaled = normalize_weights(weights)
        signed = normalize_weights(weights, encoding="bipolar")
    np.testing.assert_array_equal(signed, [-1.0, -0.5, 0.0, 1.0])
    assert signed.dtype == original.dtype
    np.testing.assert_array_equal(scaled, [0.0, 0.25, 0.5, 1.0])
    assert scaled.dtype == original.dtype
    np.testing.assert_array_equal(weights, original)


def test_asymmetric_range_preserves_the_position_of_zero() -> None:
    """Zero lies two thirds of the way across this interval, even after rescaling."""
    limit = np.finfo(np.float64).max
    result = normalize_weights(np.array([-limit, 0.0, limit / 2]))
    np.testing.assert_allclose(result, [0.0, 2 / 3, 1.0], rtol=1e-15, atol=0.0)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
def test_bad_checkpoint_preserves_the_previous_inference(invalid: float) -> None:
    """Reject an invalid weight before replacing the loaded and packed matrices.

    Parameters
    ----------
    invalid : float
        Value outside the finite real numbers.
    """
    first = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64, seed=11)
    last = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64, seed=12)
    layers = {"first": first, "last": last}
    initial = {"first.weight": np.array([[1, 0]]), "last.weight": np.array([[0, 1]])}
    SCBridge.load_from_state_dict(initial, layers)
    replacement = {"first.weight": np.array([[0, 1]]), "last.weight": np.array([[invalid, 1.0]])}
    with pytest.raises(ValueError, match=r"last\.weight.*finite"):
        SCBridge.load_from_state_dict(replacement, layers)
    np.testing.assert_array_equal(first.weights, [[1, 0]])
    np.testing.assert_array_equal(last.weights, [[0, 1]])
    np.testing.assert_array_equal(first.forward([1.0, 0.0]), [1.0])
    np.testing.assert_array_equal(last.forward([1.0, 0.0]), [0.0])


def test_complex_amplitudes_cannot_be_unipolar_probabilities() -> None:
    """A phase has no ordering on the probability axis."""
    with pytest.raises(TypeError, match="real"):
        normalize_weights(np.array([0.0, 1.0j]))


def test_unsupported_matrix_names_the_layer_and_keeps_its_weights() -> None:
    """An unsupported checkpoint type must identify the matrix that needs conversion."""
    layer = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64, seed=18)
    previous = layer.weights.copy()
    with pytest.raises(TypeError, match=r"decoder\.weight.*real"):
        SCBridge.load_from_state_dict(
            {"decoder.weight": np.array([[0.0, 1.0j]])}, {"decoder": layer}
        )
    np.testing.assert_array_equal(layer.weights, previous)


def test_empty_weights_have_no_range() -> None:
    """An empty matrix has neither endpoint."""
    with pytest.raises(ValueError, match="empty"):
        normalize_weights(np.empty((0, 2)))


def test_bipolar_checkpoint_keeps_both_signs_after_reloading(tmp_path: Path) -> None:
    """The same input excites one output and inhibits the other after a disk round trip.

    Parameters
    ----------
    tmp_path : Path
        Directory for the exported numeric weights.
    """
    source = VectorizedSCLayer.from_exported_weights(
        {"encoding": "bipolar", "weight": np.array([[-1.0], [1.0]])}, length=64, seed=21
    )
    path = tmp_path / "signed.npz"
    exported = SCBridge.export_to_numpy({"fc": source})
    np.savez(path, fc=exported["fc.weight"])
    restored = VectorizedSCLayer(n_inputs=1, n_neurons=2, length=64, sc_mode="bipolar", seed=22)
    with np.load(path, allow_pickle=False) as saved:
        SCBridge.load_from_state_dict({"fc.weight": saved["fc"]}, {"fc": restored})
    np.testing.assert_array_equal(restored.weights, source.weights)
    np.testing.assert_array_equal(restored.forward([1.0]), [-1.0, 1.0])
    np.testing.assert_array_equal(restored.forward([-1.0]), [1.0, -1.0])


def test_each_matrix_uses_the_encoding_of_its_own_layer() -> None:
    """The lowest signed integer has no positive counterpart in its own format."""
    unsigned = VectorizedSCLayer(n_inputs=3, n_neurons=1, length=64, seed=23)
    signed = VectorizedSCLayer(n_inputs=3, n_neurons=1, length=64, sc_mode="bipolar", seed=24)
    weights = np.array([[-128, 0, 64]], dtype=np.int8)
    layers = {"on": unsigned, "signed": signed}
    SCBridge.load_from_state_dict({"on.weight": weights, "signed.weight": weights}, layers)
    stored = SCBridge.export_to_numpy(layers)
    np.testing.assert_array_equal(stored["on.weight"], [[0, 2 / 3, 1]])
    np.testing.assert_array_equal(stored["signed.weight"], [[-1, 0, 0.5]])
    np.testing.assert_array_equal(weights, [[-128, 0, 64]])


def test_bipolar_constant_and_zero_weights_keep_their_meaning() -> None:
    """An inhibitory constant is distinct from both silence and excitation."""
    layer = VectorizedSCLayer(n_inputs=1, n_neurons=1, length=64, sc_mode="bipolar", seed=25)
    SCBridge.load_from_state_dict({"fc.weight": np.array([[-3.0]])}, {"fc": layer})
    np.testing.assert_array_equal(layer.forward([1.0]), [-1.0])
    with np.errstate(divide="raise", invalid="raise"):
        SCBridge.load_from_state_dict({"fc.weight": np.zeros((1, 1))}, {"fc": layer})
    np.testing.assert_array_equal(layer.weights, [[0.0]])


def test_unknown_encoding_cannot_silently_discard_a_sign() -> None:
    """Only the two encodings supported by the layers have a conversion rule."""
    with pytest.raises(ValueError, match="encoding"):
        normalize_weights(np.array([-1, 0, 1]), encoding="other")


def test_subnormal_weights_do_not_lose_the_smallest_step() -> None:
    """Halving every interval across zero would collapse the two endpoints."""
    step = np.finfo(np.float64).smallest_subnormal
    weights = np.array([-step, 0.0, step])
    np.testing.assert_array_equal(normalize_weights(weights), [0.0, 0.5, 1.0])
    np.testing.assert_array_equal(normalize_weights(weights, encoding="bipolar"), [-1.0, 0.0, 1.0])


def test_an_empty_matrix_of_the_wrong_shape_does_not_block_another_layer() -> None:
    """A matrix intended for a different architecture must be skipped before scaling."""
    first = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64, seed=26)
    last = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64, seed=27)
    before = first.weights.copy()
    state = {"first.weight": np.empty((0, 2)), "last.weight": np.array([[1.0, 0.0]])}
    SCBridge.load_from_state_dict(state, {"first": first, "last": last})
    np.testing.assert_array_equal(first.weights, before)
    np.testing.assert_array_equal(last.forward([1.0, 0.0]), [1.0])
