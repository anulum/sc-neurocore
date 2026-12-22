# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the export of trained weights

"""Trained weights become probabilities of bitstreams."""

from __future__ import annotations

import math
from typing import Any

import pytest

pytest.importorskip("torch")
import torch

from sc_neurocore.training import ConvSpikingNet, SCWeightNoiseModel, SpikingNet
from sc_neurocore.training.sc_weight_export import export_sc_layers


def _dense(net: SpikingNet) -> list[torch.nn.Linear]:
    return [layer for layer in net.linears if isinstance(layer, torch.nn.Linear)]


def _single(weight: list[list[float]], bias: list[float]) -> SpikingNet:
    """Build a network of one layer with the given weights."""
    net = SpikingNet(len(weight[0]), 1, len(weight), n_layers=0)
    with torch.no_grad():
        for layer in _dense(net):
            layer.weight.copy_(torch.tensor(weight))
            layer.bias.copy_(torch.tensor(bias))
    return net


def _wide(value: float) -> SpikingNet:
    """Build two equal layers of 200 by 200 weights, all at ``value`` but for the ends."""
    net = SpikingNet(200, 200, 200, n_layers=1)
    with torch.no_grad():
        for layer in _dense(net):
            layer.weight.fill_(value)
            layer.weight[0, :2] = torch.tensor([-1.0, 1.0])
    return net


def test_a_layer_without_bias_is_exported() -> None:
    """The export takes any weight matrix; a layer without bias names none."""
    layers = export_sc_layers([(torch.tensor([[1.0, 3.0]]), None)])

    assert layers[0]["weight"].tolist() == [[0.0, 1.0]] and "bias" not in layers[0]


def test_a_unipolar_export_maps_the_weights_to_probabilities() -> None:
    """The smallest weight becomes 0 and the largest 1; the bias stays as trained."""
    (layer,) = _single([[-2.0, 1.0], [2.0, 0.0]], [0.5, -3.0]).to_sc_weights()

    assert layer["encoding"] == "unipolar"
    torch.testing.assert_close(layer["weight"], torch.tensor([[0.0, 0.75], [1.0, 0.5]]))
    assert layer["bias"].tolist() == [0.5, -3.0]
    assert (layer["weight_scale"].item(), layer["weight_offset"].item()) == (4.0, -2.0)
    assert "noise_model" not in layer and not layer["bias"].requires_grad


def test_a_bipolar_export_keeps_the_signs_and_scales_the_bias() -> None:
    """Weights and bias are divided by the largest magnitude, which is part of the export."""
    (layer,) = _single([[-4.0, 2.0]], [2.0]).to_sc_weights(encoding="bipolar")

    assert layer["encoding"] == "bipolar"
    assert layer["weight"].tolist() == [[-1.0, 0.5]]
    assert layer["bias"].tolist() == [0.5]
    assert layer["weight_scale"].item() == 4.0 and "weight_offset" not in layer


@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
def test_a_layer_without_weights_is_exported_as_silent(encoding: str) -> None:
    """Weights that are all zero have no range; they stay zero."""
    (layer,) = _single([[0.0, 0.0]], [0.25]).to_sc_weights(encoding=encoding)

    assert layer["weight"].tolist() == [[0.0, 0.0]]
    assert (layer["bias"].tolist(), layer["weight_scale"].item()) == ([0.25], 1.0)


def test_equal_weights_are_restored_from_their_offset() -> None:
    """Weights without a range carry their value in the offset."""
    (layer,) = _single([[0.75, 0.75]], [0.0]).to_sc_weights()

    assert layer["weight"].tolist() == [[0.0, 0.0]]
    assert (layer["weight_offset"].item(), layer["weight_scale"].item()) == (0.75, 1.0)


@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
def test_a_convolution_is_exported_with_one_row_for_each_kernel(encoding: str) -> None:
    """The four layers of the network become matrices with the values of their weights."""
    net = ConvSpikingNet(n_output=3)
    layers = net.to_sc_weights(encoding=encoding)

    trained = [net.conv1.weight, net.conv2.weight, net.fc1.weight, net.fc2.weight]
    biases = [net.conv1.bias, net.conv2.bias, net.fc1.bias, net.fc2.bias]
    assert [tuple(layer["weight"].shape) for layer in layers] == [
        (32, 25),
        (64, 800),
        (128, 1024),
        (3, 128),
    ]
    for layer, weight, bias in zip(layers, trained, biases, strict=True):
        rows, trained_bias = weight.detach().flatten(1), torch.as_tensor(bias).detach()
        if encoding == "bipolar":
            torch.testing.assert_close(layer["weight"] * layer["weight_scale"], rows)
            torch.testing.assert_close(layer["bias"] * layer["weight_scale"], trained_bias)
        else:
            restored = layer["weight"] * layer["weight_scale"] + layer["weight_offset"]
            torch.testing.assert_close(restored, rows)
            assert (layer["weight"].min().item(), layer["weight"].max().item()) == (0.0, 1.0)
            assert torch.equal(layer["bias"], trained_bias)


@pytest.mark.parametrize("net", [SpikingNet(3, 4, 2), ConvSpikingNet(2)])
def test_the_bias_can_be_left_out(net: SpikingNet | ConvSpikingNet) -> None:
    """An export without bias names none."""
    assert all("bias" not in layer for layer in net.to_sc_weights(include_bias=False))
    assert all("bias" in layer for layer in net.to_sc_weights())


@pytest.mark.parametrize(("encoding", "low"), [("unipolar", 0.0), ("bipolar", -1.0)])
def test_binomial_noise_samples_a_bitstream_for_each_weight(encoding: str, low: float) -> None:
    """A weight becomes the share of ones among 64 bits drawn with its probability."""
    model = SCWeightNoiseModel(mode="binomial", bitstream_length=64, seed=17)
    first, second = _wide(-0.4).to_sc_weights(noise_model=model, encoding=encoding)

    for layer in (first, second):
        ones = (layer["weight"] - low) / (1.0 - low) * 64
        torch.testing.assert_close(ones, ones.round(), rtol=0.0, atol=1e-4)
        # The probability is 0.3 in both encodings; the bounds are five standard errors.
        assert ones[1:].mean().item() == pytest.approx(64 * 0.3, abs=0.1)
        assert ones[1:].var().item() == pytest.approx(64 * 0.3 * 0.7, rel=0.04)
        assert ones[0, :2].tolist() == [0.0, 64.0]
        assert layer["noise_model"] == {
            "mode": "binomial",
            "bitstream_length": 64,
            "seed": 17,
            "sigma": 0.0,
        }
    assert not torch.equal(first["weight"], second["weight"])


@pytest.mark.parametrize(("encoding", "low"), [("unipolar", 0.0), ("bipolar", -1.0)])
def test_gaussian_noise_spreads_the_probability(encoding: str, low: float) -> None:
    """The probability gets normal noise of the given width and stays inside [0, 1]."""
    noise = {"mode": "gaussian", "sigma": 0.02, "seed": 11}
    first, second = _wide(0.0).to_sc_weights(noise_model=noise, encoding=encoding)

    for layer in (first, second):
        probability = (layer["weight"] - low) / (1.0 - low)
        assert probability[1:].mean().item() == pytest.approx(0.5, abs=5e-4)
        assert probability[1:].std().item() == pytest.approx(0.02, rel=0.02)
        assert layer["noise_model"]["sigma"] == 0.02
    assert not torch.equal(first["weight"], second["weight"])
    wide = {"mode": "gaussian", "sigma": 2.0}
    (layer, _) = _wide(0.0).to_sc_weights(noise_model=wide, encoding=encoding)
    assert (layer["weight"].min().item(), layer["weight"].max().item()) == (low, 1.0)


def test_noise_follows_its_seed() -> None:
    """One seed repeats the export, another one changes it."""
    net = SpikingNet(5, 8, 3)

    def export(seed: int) -> torch.Tensor:
        model = SCWeightNoiseModel(mode="binomial", bitstream_length=32, seed=seed)
        weight: torch.Tensor = net.to_sc_weights(noise_model=model)[0]["weight"]
        return weight

    assert torch.equal(export(17), export(17))
    assert not torch.equal(export(17), export(18))


@pytest.mark.parametrize("net", [SpikingNet(3, 4, 2), ConvSpikingNet(2)])
def test_a_noise_model_can_be_given_by_name(net: SpikingNet | ConvSpikingNet) -> None:
    """A name takes the default settings; ``none`` leaves the weights as they are."""
    plain = net.to_sc_weights()
    named = net.to_sc_weights(noise_model="binomial")
    model = net.to_sc_weights(noise_model=SCWeightNoiseModel())
    none = net.to_sc_weights(noise_model="none")

    for a, b, c, d in zip(plain, named, model, none, strict=True):
        assert torch.equal(b["weight"], c["weight"]) and not torch.equal(a["weight"], b["weight"])
        assert torch.equal(a["weight"], d["weight"])
        assert (b["noise_model"]["bitstream_length"], d["noise_model"]["mode"]) == (256, "none")


@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
def test_the_mode_none_ignores_the_width_of_the_noise(encoding: str) -> None:
    """A model without noise changes nothing, whatever its other settings say."""
    net = SpikingNet(3, 4, 2)
    silent = SCWeightNoiseModel(mode="none", sigma=0.3)

    plain = net.to_sc_weights(encoding=encoding)
    exported = net.to_sc_weights(noise_model=silent, encoding=encoding)

    for expected, layer in zip(plain, exported, strict=True):
        assert torch.equal(layer["weight"], expected["weight"])
        assert layer["noise_model"]["sigma"] == 0.3


@pytest.mark.parametrize("noise", [None, "binomial", "gaussian"])
@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
def test_exported_values_are_cut_from_the_training(encoding: str, noise: str | None) -> None:
    """No exported tensor carries a gradient or changes when the network trains on."""
    net = SpikingNet(3, 4, 2)
    for layer in net.to_sc_weights(noise_model=noise, encoding=encoding):
        tensors = [value for value in layer.values() if isinstance(value, torch.Tensor)]
        assert len(tensors) == (4 if encoding == "unipolar" else 3)
        assert not any(value.requires_grad for value in tensors)
        before = [value.clone() for value in tensors]
        with torch.no_grad():
            for parameter in net.parameters():
                parameter.add_(1.0)
        assert all(map(torch.equal, before, tensors))


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"mode": "shot"}, "unsupported SC weight noise mode: shot"),
        ({"bitstream_length": 0}, "bitstream_length must be positive"),
        ({"sigma": -0.1}, "sigma must be non-negative and finite"),
        ({"sigma": math.nan}, "sigma must be non-negative and finite"),
        ({"sigma": math.inf}, "sigma must be non-negative and finite"),
    ],
)
def test_a_noise_model_without_meaning_is_refused(settings: dict[str, Any], message: str) -> None:
    """The mode is known, the bitstream has a length and the width is a finite number."""
    with pytest.raises(ValueError, match=message):
        SCWeightNoiseModel(**settings)
    with pytest.raises(ValueError, match=message):
        SpikingNet(3, 4, 2).to_sc_weights(noise_model=settings)


@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_network_that_diverged_is_not_exported(value: float, encoding: str) -> None:
    """A weight or bias that is not finite is refused with the number of its layer."""
    net = SpikingNet(3, 4, 2, n_layers=1)
    second = _dense(net)[1]
    with torch.no_grad():
        second.bias[1] = value
    with pytest.raises(ValueError, match="layer 1: the bias is not finite"):
        net.to_sc_weights(encoding=encoding)
    assert len(net.to_sc_weights(include_bias=False, encoding=encoding)) == 2

    with torch.no_grad():
        second.weight[0, 2] = value
    with pytest.raises(ValueError, match="layer 1: the weights or their range are not finite"):
        net.to_sc_weights(include_bias=False, encoding=encoding)


def test_a_range_beyond_the_number_format_is_refused() -> None:
    """Two finite weights whose distance overflows have no unipolar form."""
    net = _single([[-3e38, 3e38]], [0.0])

    with pytest.raises(ValueError, match="layer 0: the weights or their range are not finite"):
        net.to_sc_weights()
    assert net.to_sc_weights(encoding="bipolar")[0]["weight"].tolist() == [[-1.0, 1.0]]


@pytest.mark.parametrize("net", [SpikingNet(3, 4, 2), ConvSpikingNet(2)])
def test_an_unknown_encoding_is_refused(net: SpikingNet | ConvSpikingNet) -> None:
    """Weights are exported for AND or XNOR gates only."""
    with pytest.raises(ValueError, match="encoding must be 'unipolar' or 'bipolar'"):
        net.to_sc_weights(encoding="ternary")
