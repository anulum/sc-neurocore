# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Conversion of layers and networks to integer layers

"""Compare converted layers with the layers and networks that they come from."""

from __future__ import annotations

from typing import Any

from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from sc_neurocore.integrations import (
    LoihiNetworkConfig,
    SCtoLavaConverter,
    export_weights_loihi,
    loihi_layer_step,
    loihi_threshold_from_sc,
)
import sc_neurocore.integrations as integrations
import sc_neurocore.integrations.lava_bridge as lava_bridge
from sc_neurocore.integrations.loihi_conversion import WeightEncoding
from sc_neurocore.integrations.loihi_layer import LoihiReset
from sc_neurocore.layers import SCDenseLayer, VectorizedSCLayer
from sc_neurocore.neurons import StochasticLIFNeuron


def _run(config: LoihiNetworkConfig, inputs: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Return the spikes of a layer, one row for each step of the input."""
    membrane = np.zeros(config.n_outputs, dtype=np.int64)
    rows = []
    for step in inputs:
        membrane, spikes = loihi_layer_step(config, membrane, step)
        rows.append(spikes)
    return np.array(rows)


def test_the_package_offers_the_lava_classes_only_with_lava() -> None:
    """Each public name exists, and the two Lava classes appear together with Lava."""
    names = {"SCDenseProcess", "PySCDenseModel"}

    assert all(hasattr(integrations, name) for name in integrations.__all__)
    assert names.issubset(integrations.__all__) is integrations.HAS_LAVA
    assert {name for name in names if hasattr(integrations, name)} == (
        names if integrations.HAS_LAVA else set()
    )


def test_the_earlier_import_path_gives_the_same_objects() -> None:
    """The names that moved out of the bridge are the same objects there."""
    for name in (
        "LoihiNetworkConfig",
        "SCtoLavaConverter",
        "export_weights_loihi",
        "loihi_threshold_from_sc",
    ):
        assert getattr(lava_bridge, name) is getattr(integrations, name)


@pytest.mark.parametrize(
    ("encoding", "expected"),
    [("bipolar", [-127, 0, 127, -64]), ("unipolar", [0, 64, 127, 32])],
)
def test_a_probability_becomes_the_weight_that_it_stands_for(
    encoding: WeightEncoding, expected: list[int]
) -> None:
    """A bipolar probability is centred at one half; a unipolar one is the weight."""
    weights = export_weights_loihi(np.array([[0.0, 0.5, 1.0, 0.25]]), 8, 0, encoding)

    assert weights.dtype == np.int32
    assert weights.tolist() == [expected]


def test_the_bipolar_encoding_is_the_default() -> None:
    """A call without an encoding keeps one half as zero, and clips to the unit interval."""
    weights = np.array([[-0.5, 0.5, 1.5]])

    assert export_weights_loihi(weights).tolist() == [[-127, 0, 127]]
    assert export_weights_loihi(weights, 4, 2).tolist() == [[-28, 0, 28]]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ((np.array([[np.nan]]),), "weights must be finite"),
        ((np.array([[0.5]]), 1), r"weight_bits must be in \[2, 32\], got 1"),
        ((np.array([[0.5]]), 33), r"weight_bits must be in \[2, 32\], got 33"),
        ((np.array([[0.5]]), 8, -1), "weight_exp -1 does not fit 8 bits in int32"),
        ((np.array([[0.5]]), 8, 25), "weight_exp 25 does not fit 8 bits in int32"),
        ((np.array([[0.5]]), 8, 0, "ternary"), "encoding must be 'unipolar' or 'bipolar'"),
    ],
)
def test_weights_that_have_no_integer_form_are_refused(
    arguments: tuple[Any, ...], message: str
) -> None:
    """A weight, a width, an exponent and an encoding are checked."""
    with pytest.raises(ValueError, match=message):
        export_weights_loihi(*arguments)


def test_the_largest_exponent_and_width_fit() -> None:
    """The limits of the refusals still give exact integers."""
    one = np.array([[1.0]])

    assert export_weights_loihi(one, 8, 24).item() == 127 << 24
    assert export_weights_loihi(one, 32).item() == 2**31 - 1
    assert export_weights_loihi(one, 2).item() == 1


def test_a_threshold_has_the_scale_of_the_weights() -> None:
    """A threshold of one equals the largest weight."""
    assert [loihi_threshold_from_sc(1.0, bits) for bits in (4, 8, 16)] == [7, 127, 32767]
    assert loihi_threshold_from_sc(2.5) == 318
    with pytest.raises(ValueError, match="weight_bits"):
        SCtoLavaConverter(weight_bits=0)


@pytest.mark.parametrize("reset", ["zero", "subtract"])
@settings(deadline=None, max_examples=60)
@given(data=st.data())
def test_the_integer_step_equals_a_calculation_with_python_integers(
    reset: LoihiReset, data: st.DataObject
) -> None:
    """Decay, input, bias, comparison and reset agree with exact integers."""
    n_in, n_out = data.draw(st.integers(1, 4)), data.draw(st.integers(1, 3))
    weight = st.integers(-(2**31), 2**31 - 1)
    rows = data.draw(
        st.lists(st.lists(weight, min_size=n_in, max_size=n_in), min_size=n_out, max_size=n_out)
    )
    thresholds = data.draw(st.lists(st.integers(1, 2**33), min_size=n_out, max_size=n_out))
    bias = data.draw(
        st.none() | st.lists(st.integers(-(2**33), 2**33), min_size=n_out, max_size=n_out)
    )
    decay = data.draw(st.integers(0, 256))
    config = LoihiNetworkConfig(
        n_inputs=n_in,
        n_outputs=n_out,
        weights=np.array(rows, dtype=np.int32),
        thresholds=np.array(thresholds, dtype=np.int64),
        decay=decay,
        bias=None if bias is None else np.array(bias, dtype=np.int64),
        reset=reset,
    )
    membrane = np.zeros(n_out, dtype=np.int64)
    exact = [0] * n_out
    for _ in range(6):
        inputs = data.draw(st.lists(st.integers(0, 1), min_size=n_in, max_size=n_in))
        before = membrane.copy()
        after, spikes = loihi_layer_step(config, membrane, inputs)
        assert np.array_equal(membrane, before)
        membrane = after
        fired = []
        for i in range(n_out):
            exact[i] = exact[i] * decay // 256 + sum(
                w for w, spike in zip(rows[i], inputs, strict=True) if spike
            )
            exact[i] += 0 if bias is None else bias[i]
            fired.append(int(exact[i] >= thresholds[i]))
            if fired[-1]:
                exact[i] = exact[i] - thresholds[i] if reset == "subtract" else 0
        assert spikes.tolist() == fired
        assert membrane.tolist() == exact


@pytest.mark.parametrize("sc_mode", ["unipolar", "bipolar"])
def test_a_vectorized_layer_keeps_the_sign_and_the_size_of_its_weights(sc_mode: str) -> None:
    """Zero stays zero, a small excitatory weight does not inhibit, and the bias follows."""
    layer = VectorizedSCLayer(
        n_inputs=6, n_neurons=3, use_gpu=False, sc_mode=sc_mode, seed=5, bias=[0.5, -1.0, 0.0]
    )

    config = SCtoLavaConverter(weight_bits=12).convert_dense_layer(layer)

    assert (config.n_inputs, config.n_outputs, config.weight_bits) == (6, 3, 12)
    assert np.allclose(config.weights / 2047, layer.weights, rtol=0.0, atol=0.5 / 2047)
    assert config.bias is not None
    assert config.bias.tolist() == [1024, -2047, 0]
    assert (config.thresholds.tolist(), config.decay, config.reset) == ([2047] * 3, 128, "zero")


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("sc_mode", ["unipolar", "bipolar"])
def test_a_dense_layer_spikes_like_its_integer_layer(sc_mode: str, shared: bool) -> None:
    """With weights at the ends of their range the bitstreams are exact, and so is the layer."""
    rng = np.random.default_rng(11)
    ends = np.where(rng.integers(0, 2, (3, 8)) == 1, 0.8, -0.4)
    layer = SCDenseLayer(
        n_neurons=3,
        x_inputs=np.linspace(0.1, 0.9, 8).tolist(),
        weight_values=ends[0].tolist() if shared else ends.tolist(),
        x_min=0.0,
        x_max=1.0,
        w_min=-0.4,
        w_max=0.8,
        length=400,
        y_min=-0.05,
        y_max=0.45,
        dt_ms=0.5,
        neuron_params={
            "noise_std": 0.0,
            "tau_mem": 16.0,
            "v_threshold": 0.7,
            "v_rest": 0.2,
            "v_reset": 0.2,
            "resistance": 1.7,
        },
        base_seed=3,
        sc_mode=sc_mode,
    )
    layer.run(400)
    trains = layer.get_spike_trains()

    config = SCtoLavaConverter(weight_bits=30).convert_dense_layer(layer)
    spikes = np.stack(
        [
            _run(config, layer.sources[0 if shared else i].pre_matrix.T)[:, i]
            for i in range(layer.n_neurons)
        ]
    )

    assert config.decay == 248
    assert trains.sum(axis=1).min() > 5
    assert np.array_equal(spikes, trains)


def _dense(**changes: Any) -> SCDenseLayer:
    """Return a small layer without noise."""
    arguments: dict[str, Any] = {
        "n_neurons": 2,
        "x_inputs": [0.2, 0.4],
        "weight_values": [0.25, 0.75],
        "x_min": 0.0,
        "x_max": 1.0,
        "w_min": 0.0,
        "w_max": 1.0,
        "neuron_params": {"noise_std": 0.0},
    }
    return SCDenseLayer(**{**arguments, **changes})


def test_a_dense_layer_receives_the_mean_current_of_its_bitstreams() -> None:
    """A weight of 0.75 in place of 0.25 carries three times the current."""
    config = SCtoLavaConverter().convert_dense_layer(_dense())

    assert config.weights.tolist() == [[42, 127], [42, 127]]
    # One input at 0.75 carries 0.1 * 0.75 / 2 = 0.0375; the threshold is 1.
    assert config.thresholds.tolist() == [round(127 / 0.0375)] * 2
    assert config.decay == round(256 * 0.95)


def test_a_dense_layer_without_input_current_is_converted() -> None:
    """Weights that are all zero keep the threshold in the unit of the weights."""
    config = SCtoLavaConverter().convert_dense_layer(_dense(weight_values=[0.0, 0.0]))

    assert not config.weights.any()
    assert config.thresholds.tolist() == [127, 127]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"neuron_params": {}}, "the integer neuron has no noise, but noise_std is 0.02"),
        (
            {"neuron_params": {"noise_std": 0.0, "v_reset": -0.1}},
            "the integer neuron returns to rest, but v_reset is -0.1 and v_rest is 0",
        ),
        ({"n_neurons": 0}, "a layer without neurons cannot be converted"),
        (
            {"neuron_params": {"noise_std": 0.0, "v_threshold": 1e-4}},
            "the threshold 0.0001 rounds to 0 beside weights up to 0.0375; more than 8",
        ),
        (
            {"neuron_params": {"noise_std": 0.0, "tau_mem": 0.5}},
            r"the membrane decay must lie in \[0, 1\], got -1",
        ),
    ],
)
def test_a_dense_layer_that_has_no_integer_form_is_refused(
    changes: dict[str, Any], message: str
) -> None:
    """Noise, another reset, a vanishing threshold and an unstable leak are named."""
    with pytest.raises(ValueError, match=message):
        SCtoLavaConverter().convert_dense_layer(_dense(**changes))


@pytest.mark.parametrize("weight_bits", [8, 32])
@pytest.mark.parametrize(
    ("weight", "message"),
    [
        (float("nan"), "weights must be finite"),
        (float("-inf"), "weights must be finite"),
        (1.5, r"a weight of size 1.5 lies outside \[-1, 1\]"),
        (-1.25, r"a weight of size 1.25 lies outside \[-1, 1\]"),
    ],
)
def test_an_assigned_weight_outside_the_range_is_refused(
    weight_bits: int, weight: float, message: str
) -> None:
    """A layer whose weights a caller replaced gives no integer beyond the width."""
    layer = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64)
    layer.weights = np.array([[0.5, weight]])
    with pytest.raises(ValueError, match=message):
        SCtoLavaConverter(weight_bits).convert_dense_layer(layer)


@pytest.mark.parametrize("weight_bits", [2, 8, 32])
def test_the_ends_of_the_weight_range_are_converted(weight_bits: int) -> None:
    """One and minus one are the largest integers of the width."""
    layer = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64)
    layer.weights = np.array([[1.0, -1.0]])
    largest = 2 ** (weight_bits - 1) - 1

    config = SCtoLavaConverter(weight_bits).convert_dense_layer(layer)

    assert config.weights.tolist() == [[largest, -largest]]


@pytest.mark.parametrize("bias", [float("nan"), float("inf"), 1e17])
def test_a_bias_without_an_integer_form_is_refused(bias: float) -> None:
    """A bias that is not finite or leaves 64 bits is named."""
    layer = VectorizedSCLayer(n_inputs=2, n_neurons=1, length=64)
    layer.bias_values = np.array([bias])
    with pytest.raises(ValueError, match="the bias must be finite and fit 64 bits"):
        SCtoLavaConverter().convert_dense_layer(layer)


@pytest.mark.parametrize("weight", [1e-20, 1e-310])
def test_a_threshold_beyond_64_bits_is_refused(weight: float) -> None:
    """Weights that are tiny beside the threshold would need larger integers."""
    layer = _dense(weight_values=[weight, 0.0])
    with pytest.raises(ValueError, match="the threshold 1 does not fit 64 bits beside weights up"):
        SCtoLavaConverter().convert_dense_layer(layer)


def test_an_object_without_weights_is_refused() -> None:
    """Something else than a dense layer is named by its type."""
    with pytest.raises(TypeError, match="StochasticLIFNeuron is no dense stochastic layer"):
        SCtoLavaConverter().convert_dense_layer(StochasticLIFNeuron())


@pytest.mark.parametrize("learnt", [False, True])
def test_a_trained_network_spikes_like_its_integer_layers(learnt: bool) -> None:
    """Every output neuron fires in the same steps as in the trained network."""
    pytest.importorskip("torch")
    import torch

    from sc_neurocore.training import SpikingNet

    torch.manual_seed(17)
    net = SpikingNet(12, [9, 7], 5, beta=0.75, learn_beta=learnt, learn_threshold=learnt)
    with torch.no_grad():
        for linear in net.linears:
            assert isinstance(linear, torch.nn.Linear)
            linear.weight.mul_(3.0)
            linear.bias.add_(0.2)
        if learnt:
            for cell, threshold in zip(net.lifs, (0.6, 1.3, 0.9), strict=True):
                cell.get_parameter("_threshold_log").fill_(float(np.log(threshold)))
    inputs = np.random.default_rng(8).integers(0, 2, (60, 12))

    configs = SCtoLavaConverter(weight_bits=24).convert_training_model(net)
    spikes = inputs
    for config in configs:
        spikes = _run(config, spikes)

    assert [config.decay for config in configs] == [192] * 3
    assert [(config.n_inputs, config.n_outputs) for config in configs] == [(12, 9), (9, 7), (7, 5)]
    trained = np.array(
        [
            net(torch.tensor(inputs[: t + 1, None], dtype=torch.float32))[0][0].tolist()
            for t in range(len(inputs))
        ]
    )
    assert trained[-1].min() > 0.0
    assert np.array_equal(np.cumsum(spikes, axis=0), trained)


def test_a_network_that_is_not_fully_connected_is_refused() -> None:
    """The weights of a convolution are no dense layer."""
    pytest.importorskip("torch")
    from sc_neurocore.training import ConvSpikingNet

    network: Any = ConvSpikingNet(10)
    with pytest.raises(TypeError, match="ConvSpikingNet is no fully connected spiking network"):
        SCtoLavaConverter().convert_training_model(network)
