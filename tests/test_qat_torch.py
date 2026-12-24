# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — tests of the quantised spiking networks

"""The networks compute with the weights they export, and their gradients train them.

A plain network that carries the exported weights is the reference of each quantised one,
the bitstreams of the package are the reference of the noise.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

pytest.importorskip("torch")
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.qat import (
    LSQPACTLIFNet,
    QuantizedLIFNet,
    QuantizedLinear,
    SCAwareLIFNet,
    SCAwareLinear,
    ste_quantize,
)
from sc_neurocore.training import SpikingNet, fast_sigmoid
from sc_neurocore.utils.bitstreams import bipolar_to_value, generate_bipolar_bitstream
from sc_neurocore.utils.rng import RNG

Network = QuantizedLIFNet | SCAwareLIFNet | LSQPACTLIFNet
Exported = list[tuple[Any, Any]]


def _spikes(n_input: int, steps: int = 12, batch: int = 5) -> torch.Tensor:
    return 3.0 * torch.rand(steps, batch, n_input)


def _dense(net: torch.nn.Module) -> list[torch.nn.Linear]:
    return [module for module in net.modules() if isinstance(module, torch.nn.Linear)]


def _plain(net: Network, exported: Exported, widths: list[int], beta: float) -> SpikingNet:
    """Return an ordinary network with the exported weight and bias of each layer."""
    plain = SpikingNet(_dense(net)[0].in_features, widths, net.n_output, beta=beta)
    assert len(exported) == len(widths) + 1
    with torch.no_grad():
        for layer, (weight, bias) in zip(_dense(plain), exported, strict=True):
            layer.weight.copy_(torch.as_tensor(weight))
            layer.bias.copy_(torch.as_tensor(bias))
    return plain


@settings(deadline=None)
@given(
    values=st.lists(st.floats(-1e3, 1e3, width=32), min_size=1, max_size=20),
    n_bits=st.integers(2, 12),
    symmetric=st.booleans(),
)
def test_values_move_to_the_nearest_level(
    values: list[float], n_bits: int, symmetric: bool
) -> None:
    """The levels are evenly spaced over the range, and no value moves by more than half a step."""
    x = torch.tensor(values, dtype=torch.float64)
    rounded = ste_quantize(x, n_bits, symmetric)
    if symmetric:
        high = max(float(x.abs().max()), 1e-8)
        low, step = -high, high / (2 ** (n_bits - 1) - 1)
    else:
        low, high = float(x.min()), max(float(x.max()), float(x.min()) + 1e-8)
        step = (high - low) / (2**n_bits - 1)

    exact = 1e-12  # what is left of doubles up to 1000 after a few operations
    assert bool(((rounded - x).abs() <= step / 2 + exact).all())
    nearest = low + ((rounded - low) / step).round() * step
    assert bool(((rounded - nearest).abs() <= exact).all())
    assert float(rounded.min()) >= low - exact and float(rounded.max()) <= high + exact


def test_levels_of_two_bits() -> None:
    """The symmetric grid has three levels around zero, the other one four from end to end."""
    x = torch.tensor([-0.9, -0.4, 0.0, 0.5, 1.2])
    assert ste_quantize(x, 2).tolist() == pytest.approx([-1.2, 0.0, 0.0, 0.0, 1.2])
    assert ste_quantize(x, 2, symmetric=False).tolist() == pytest.approx(
        [-0.9, -0.2, -0.2, 0.5, 1.2]
    )


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("value", [0.0, 0.75])
def test_equal_values_stay_as_they_are(value: float, symmetric: bool) -> None:
    """A tensor without a range is not divided by zero."""
    x = torch.full((5,), value)
    torch.testing.assert_close(ste_quantize(x, 8, symmetric), x)


@pytest.mark.parametrize("symmetric", [True, False])
def test_the_gradient_ignores_the_rounding(symmetric: bool) -> None:
    """Each input gets the gradient of its rounded value, the largest and smallest ones too."""
    x = torch.linspace(-1.0, 2.0, 7, requires_grad=True)
    weight = torch.arange(1.0, 8.0)
    torch.autograd.backward((weight * ste_quantize(x, 3, symmetric)).sum())
    assert x.grad is not None and torch.equal(x.grad, weight)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize(
    ("n_bits", "dtype"),
    [
        (2, torch.int8),
        (8, torch.int8),
        (9, torch.int16),
        (16, torch.int16),
        (17, torch.int32),
        (24, torch.int32),
    ],
)
def test_an_exported_layer_is_the_layer(n_bits: int, dtype: torch.dtype, bias: bool) -> None:
    """The codes use the whole width without overflow and give the weights of the forward pass."""
    torch.manual_seed(3)
    layer = QuantizedLinear(6, 4, n_bits=n_bits, bias=bias)
    exported = layer.export_quantized()
    codes = exported["weight_int"]
    assert codes.dtype == dtype and exported["n_bits"] == n_bits
    assert int(codes.abs().max()) == 2 ** (n_bits - 1) - 1

    x = torch.randn(3, 6)
    expected = layer(x).detach()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.add_(1.0)
    assert ("bias" in exported) == bias
    output = torch.nn.functional.linear(x, codes * exported["scale"], exported.get("bias"))
    assert torch.equal(output, expected)


def test_the_largest_weight_has_a_code_of_the_grid() -> None:
    """In float32 the division of 0.7 by its step of 24 bits ends one code beyond the grid."""
    layer = QuantizedLinear(2, 1, n_bits=24, bias=False)
    with torch.no_grad():
        layer.linear.weight.copy_(torch.tensor([[0.7, -0.7]]))
    assert layer.export_quantized()["weight_int"].tolist() == [[8388607, -8388607]]


def test_a_layer_trains_through_the_rounding() -> None:
    """Descent on the rounded weights finds a target that two bits can hold."""
    torch.manual_seed(1)
    layer = QuantizedLinear(4, 3, n_bits=2, bias=False)
    target = torch.tensor([[1.0, 0.0, -1.0, 1.0], [0.0, 0.0, 1.0, 0.0], [-1.0, 1.0, 0.0, 0.0]])
    optimiser = torch.optim.SGD(layer.parameters(), lr=0.1)
    for _ in range(300):
        x = torch.randn(16, 4)
        optimiser.zero_grad()
        torch.autograd.backward(torch.nn.functional.mse_loss(layer(x), x @ target.T))
        optimiser.step()
    exported = layer.export_quantized()
    assert torch.equal(exported["weight_int"], target.to(torch.int8))


@pytest.mark.parametrize("weight", [-1.0, -0.8, 0.0, 0.5, 0.95])
def test_the_noise_is_that_of_a_bitstream(weight: float) -> None:
    """Weights in training spread like the values read back from streams of the package."""
    length = 64
    rng = RNG(5)
    read_back = [
        bipolar_to_value(generate_bipolar_bitstream(weight, length, rng=rng)) for _ in range(4000)
    ]
    torch.manual_seed(5)
    layer = SCAwareLinear(1, 40_000, bitstream_length=length, bias=False)
    with torch.no_grad():
        layer.linear.weight.fill_(weight)
    noisy = layer(torch.ones(1)).detach()

    assert float(noisy.std()) == pytest.approx(math.sqrt((1 - weight**2) / length), rel=0.02)
    assert float(noisy.std()) == pytest.approx(float(np.std(read_back)), rel=0.05)
    assert float(noisy.mean()) == pytest.approx(weight, abs=0.003)


def test_only_training_is_noisy() -> None:
    """Each training step draws noise again, evaluation uses the weights themselves."""
    layer = SCAwareLinear(5, 3, bitstream_length=64)
    x = torch.randn(4, 5)
    assert not torch.allclose(layer(x), layer(x))
    layer.eval()
    assert torch.equal(layer(x), layer.linear(x))


def test_the_layer_uses_weights_that_a_bitstream_can_carry() -> None:
    """Weights beyond the bipolar range count as its ends, from the first step on."""
    layer = SCAwareLinear(3, 1, bias=False).eval()
    with torch.no_grad():
        layer.linear.weight.copy_(torch.tensor([[5.0, -5.0, 0.25]]))
    assert layer(torch.eye(3)).flatten().tolist() == [1.0, -1.0, 0.25]

    torch.manual_seed(0)
    assert float(torch.nn.Linear(1, 200).weight.abs().max().detach()) <= 1.0
    narrow = SCAwareLinear(1, 200)
    assert float(narrow.linear.weight.abs().max().detach()) <= 1.0


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_a_weight_outside_the_range_can_return(sign: float) -> None:
    """Descent brings a weight back into the range but does not push it out of it."""
    layer = SCAwareLinear(1, 1, bias=False).eval()
    optimiser = torch.optim.SGD(layer.parameters(), lr=0.5)
    for start, target, expected in [(1.5, 0.0, 0.0), (1.0, 3.0, 1.0), (1.5, 3.0, 1.5)]:
        with torch.no_grad():
            layer.linear.weight.fill_(sign * start)
        for _ in range(30):
            optimiser.zero_grad()
            torch.autograd.backward(0.5 * (layer(torch.ones(1)) - sign * target).square().sum())
            optimiser.step()
        assert layer.linear.weight.item() == pytest.approx(sign * expected, abs=1e-6)


def test_the_noise_takes_no_part_in_the_gradient() -> None:
    """The gradient is the input, also where the deviation of the noise has a pole."""
    layer = SCAwareLinear(3, 1, bitstream_length=4, bias=False)
    with torch.no_grad():
        layer.linear.weight.copy_(torch.tensor([[0.999999, -0.999999, 0.3]]))
    x = torch.tensor([0.5, 2.0, -1.0])
    torch.autograd.backward(layer(x).sum())
    assert layer.linear.weight.grad is not None
    assert torch.equal(layer.linear.weight.grad[0], x)


@pytest.mark.parametrize("widths", [[7], [6, 4, 3], []])
def test_the_quantised_network_is_a_network_with_its_exported_weights(widths: list[int]) -> None:
    """Spike counts and membranes match an ordinary network with the integer weights."""
    torch.manual_seed(7)
    net = QuantizedLIFNet(5, widths, 2, n_layers=len(widths), n_bits=4, beta=0.8)
    exported = [(e["weight_int"] * e["scale"], e["bias"]) for e in net.export_quantized()]
    x = _spikes(5)
    spikes, membrane = net(x)
    assert spikes.shape == membrane.shape == (5, 2) and membrane.abs().sum() > 0
    expected = _plain(net, exported, widths, beta=0.8)(x)
    torch.testing.assert_close((spikes, membrane), expected)
    assert net.effective_bits() == 4.0


def test_the_stochastic_network_is_a_network_with_its_exported_weights() -> None:
    """In evaluation mode the exported weights, limited to the range, give the same readout."""
    torch.manual_seed(8)
    net = SCAwareLIFNet(5, 6, 2, n_layers=1, bitstream_length=32, beta=0.8)
    with torch.no_grad():
        _dense(net)[0].weight[0, 0] = 1.7
    exported = [(e["weight"], e["bias"]) for e in net.export_bipolar_weights()]
    assert all(isinstance(array, np.ndarray) for layer in exported for array in layer)
    assert exported[0][0][0, 0] == 1.0
    x = _spikes(5)
    expected = _plain(net, exported, [6], beta=0.8)(x)
    assert not torch.allclose(net(x)[1], expected[1])
    torch.testing.assert_close(net.eval()(x), expected)

    with torch.no_grad():
        for parameter in net.parameters():
            parameter.add_(1.0)
    torch.testing.assert_close(_plain(net, exported, [6], beta=0.8)(x), expected)


@pytest.mark.parametrize("per_channel", [True, False])
def test_the_learned_network_is_a_network_with_its_exported_weights(per_channel: bool) -> None:
    """Integer weights, steps and the grid of the input give the readout of the network."""
    torch.manual_seed(9)
    net = LSQPACTLIFNet(5, [6, 4], 2, weight_bits=5, act_bits=3, per_channel=per_channel)
    with torch.no_grad():
        net.input_quant.alpha.fill_(2.0)
    x = _spikes(5) - 0.5
    spikes, membrane = net(x)
    exported = net.export_quantized()
    layers = exported["layers"]
    assert [e["step"].shape for e in layers] == ([(6,), (4,), (2,)] if per_channel else [()] * 3)
    assert exported["act_bits"] == 3 and {e["n_bits"] for e in layers} == {5}
    assert float(exported["input_scale"]) == pytest.approx(2.0 / 7)

    weights = [(e["weight_int"] * e["step"].reshape(-1, 1), e["bias"]) for e in layers]
    current = (x / exported["input_scale"]).round().clamp(0, 7) * exported["input_scale"]
    expected = _plain(net, weights, [6, 4], beta=0.9)(current)
    torch.testing.assert_close((spikes, membrane), expected)


BUILDERS: list[Callable[..., Network]] = [QuantizedLIFNet, SCAwareLIFNet, LSQPACTLIFNet]


@pytest.mark.parametrize("network", [QuantizedLIFNet, SCAwareLIFNet, LSQPACTLIFNet])
def test_a_network_names_the_module_of_torch_as_its_base(network: type[torch.nn.Module]) -> None:
    """The base that release 4.3.0 documents stays in the interface beside the shared code."""
    assert torch.nn.Module in network.__bases__


@pytest.mark.parametrize("build", BUILDERS)
def test_a_network_learns(build: Callable[..., Network]) -> None:
    """Descent separates two patterns, and every parameter takes part."""
    torch.manual_seed(11)
    net = build(8, 16, 2, n_layers=1)
    if isinstance(net, LSQPACTLIFNet):
        with torch.no_grad():
            net.input_quant.alpha.fill_(1.0)  # the bound learns from inputs above it alone
    labels = torch.arange(20) % 2
    x = 0.3 + torch.nn.functional.one_hot(labels, 2).repeat(1, 4) * torch.ones(10, 20, 8)
    before = [parameter.detach().clone() for parameter in net.parameters()]
    optimiser = torch.optim.Adam(net.parameters(), lr=0.01)
    losses = []
    for _ in range(60):
        optimiser.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(x)[1] / 10, labels)
        torch.autograd.backward(loss)
        optimiser.step()
        losses.append(float(loss.detach()))
    assert losses[-1] < 0.2 * losses[0]
    assert torch.equal(net.eval()(x)[1].argmax(dim=1), labels)
    after = list(net.parameters())
    assert not any(torch.equal(old, new) for old, new in zip(before, after, strict=True))


@pytest.mark.parametrize("build", BUILDERS)
def test_a_network_uses_the_given_surrogate(build: Callable[..., Network]) -> None:
    """The surrogate shapes the gradient and leaves the output as it is."""
    x = _spikes(5)
    results = []
    for options in ({}, {"surrogate_fn": fast_sigmoid}):
        torch.manual_seed(12)
        net = build(5, 6, 2, **options)
        torch.manual_seed(13)
        spikes, _ = net(x)
        torch.autograd.backward(spikes.sum())
        gradient = _dense(net)[0].weight.grad
        assert gradient is not None
        results.append((spikes.detach(), gradient))
    assert torch.equal(results[0][0], results[1][0])
    assert not torch.allclose(results[0][1], results[1][1])


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize("value", [math.nan, math.inf])
@pytest.mark.parametrize("name", ["weight", "bias"])
def test_a_network_that_diverged_is_not_exported(
    build: Callable[..., Network], value: float, name: str
) -> None:
    """A weight or a bias that is not finite is refused, whatever the network is."""
    net = build(3, 4, 2, n_layers=1)
    net(_spikes(3))
    with torch.no_grad():
        getattr(_dense(net)[1], name)[0] = value
    export = net.export_bipolar_weights if isinstance(net, SCAwareLIFNet) else net.export_quantized
    with pytest.raises(ValueError, match="finite"):
        export()


def test_an_input_bound_that_diverged_is_not_exported() -> None:
    """The step of the input is part of the export."""
    net = LSQPACTLIFNet(3, 4, 2)
    with torch.no_grad():
        net.input_quant.alpha.fill_(math.inf)
    with pytest.raises(ValueError, match="finite bound"):
        net.export_quantized()


@pytest.mark.parametrize("build", BUILDERS)
@pytest.mark.parametrize(
    ("widths", "message"),
    [
        ({"n_hidden": 0}, "positive"),
        ({"n_hidden": 4, "n_layers": -1}, "must not be negative"),
        ({"n_hidden": [4, 3, 2], "n_layers": 1}, "names 3 hidden layers"),
    ],
)
def test_widths_of_no_network_are_refused(
    build: Callable[..., Network], widths: dict[str, Any], message: str
) -> None:
    """The networks take the widths that the ordinary one takes."""
    with pytest.raises(ValueError, match=message):
        build(3, n_output=2, **widths)


@pytest.mark.parametrize(("n_bits", "message"), [(1, ">= 2, got 1"), (25, "<= 24, got 25")])
def test_widths_without_a_usable_grid_are_refused(n_bits: int, message: str) -> None:
    """Every quantised weight and input has 2 to 24 bits."""
    refused: list[Callable[[], object]] = [
        lambda: ste_quantize(torch.ones(2), n_bits),
        lambda: ste_quantize(torch.ones(2), n_bits, symmetric=False),
        lambda: QuantizedLinear(3, 2, n_bits=n_bits),
        lambda: QuantizedLIFNet(3, 4, 2, n_bits=n_bits),
        lambda: LSQPACTLIFNet(3, 4, 2, weight_bits=n_bits),
        lambda: LSQPACTLIFNet(3, 4, 2, act_bits=n_bits),
    ]
    for build in refused:
        with pytest.raises(ValueError, match=message):
            build()


def test_a_bitstream_without_bits_is_refused() -> None:
    """A stream needs at least one bit to carry a weight."""
    with pytest.raises(ValueError, match="bitstream_length must be at least 1, got 0"):
        SCAwareLinear(3, 2, bitstream_length=0)
    with pytest.raises(ValueError, match="bitstream_length must be at least 1, got -8"):
        SCAwareLIFNet(3, 4, 2, bitstream_length=-8)


@pytest.mark.parametrize("build", BUILDERS)
def test_a_stored_network_is_the_same_network(build: Callable[..., Network]) -> None:
    """Weights, steps and bounds come back from a state dictionary."""
    torch.manual_seed(14)
    net = build(5, [6, 4], 2).eval()
    x = _spikes(5)
    expected = net(x)
    restored = build(5, [6, 4], 2).eval()
    restored.load_state_dict(net.state_dict())
    assert torch.equal(restored(x)[1], expected[1])
