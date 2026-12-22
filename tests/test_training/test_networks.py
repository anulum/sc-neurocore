# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of the trainable spiking networks

"""The trainable networks compute what their description says.

The reference is written in NumPy: the layers, the cells and the sums over the window.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

pytest.importorskip("torch")
import torch

from sc_neurocore.training import (
    ConvSpikingNet,
    SpikingNet,
    atan_surrogate,
    fast_sigmoid,
    sigmoid_surrogate,
    straight_through,
    superspike,
    triangular,
)

Array = npt.NDArray[np.float64]


def _array(tensor: torch.Tensor | None) -> Array:
    assert tensor is not None
    return tensor.detach().double().numpy()


def _dense(net: SpikingNet) -> list[torch.nn.Linear]:
    return [layer for layer in net.linears if isinstance(layer, torch.nn.Linear)]


def _lif(v: Array, current: Array, beta: float) -> tuple[Array, Array]:
    v = beta * v + current
    spike = (v > 1.0).astype(np.float64)
    return spike, v - spike


def _windows(images: Array) -> Array:
    """Return every 5 by 5 patch of a batch as (batch, row, column, channel * 25)."""
    patches = np.lib.stride_tricks.sliding_window_view(images, (5, 5), axis=(2, 3))
    batch, channels, rows, columns = patches.shape[:4]
    return patches.transpose(0, 2, 3, 1, 4, 5).reshape(batch, rows, columns, channels * 25)


def _pool(images: Array) -> Array:
    batch, channels, rows, columns = images.shape
    return images.reshape(batch, channels, rows // 2, 2, columns // 2, 2).mean(axis=(3, 5))


@pytest.mark.parametrize(
    ("hidden", "layers", "widths"),
    [([7, 5], 2, (7, 5)), (6, 3, (6, 6, 6)), (6, 0, ()), ([], 2, ()), ([4], 1, (4,))],
)
def test_a_dense_network_counts_spikes_and_sums_the_last_membrane(
    hidden: int | list[int], layers: int, widths: tuple[int, ...]
) -> None:
    """The spikes of each layer feed the next one in the same step."""
    torch.manual_seed(3)
    net = SpikingNet(4, hidden, 3, n_layers=layers, beta=0.8).double()
    with torch.no_grad():
        for layer in _dense(net):
            layer.weight.mul_(3.0)
    x = torch.randn(20, 6, 4, dtype=torch.float64)

    counts, membrane = net(x)

    assert net.hidden_widths == widths
    pairs = [(_array(layer.weight), _array(layer.bias)) for layer in _dense(net)]
    v = [np.zeros((6, width)) for width in (*widths, 3)]
    expected, total, fired = np.zeros((6, 3)), np.zeros((6, 3)), 0.0
    for step in x.numpy():
        signal = step
        for index, (weight, bias) in enumerate(pairs):
            signal, v[index] = _lif(v[index], signal @ weight.T + bias, 0.8)
            fired += signal.sum()
        expected += signal
        total += v[-1]
    assert expected.sum() > 0 and fired < 20 * sum(state.size for state in v)
    np.testing.assert_array_equal(counts.detach().numpy(), expected)
    np.testing.assert_allclose(membrane.detach().numpy(), total, atol=1e-6)


def test_a_convolutional_network_counts_spikes_and_sums_the_last_membrane() -> None:
    """Two convolutions with average pooling and two dense layers, each with its cell."""
    torch.manual_seed(4)
    net = ConvSpikingNet(n_output=3, beta=0.8).double()
    with torch.no_grad():
        for layer in (net.conv1, net.conv2, net.fc1, net.fc2):
            layer.weight.mul_(4.0)
    x = torch.rand(4, 2, 1, 28, 28, dtype=torch.float64)

    counts, membrane = net(x)

    kernels = [
        (_array(layer.weight).reshape(layer.out_channels, -1), _array(layer.bias))
        for layer in (net.conv1, net.conv2)
    ]
    dense = [(_array(layer.weight), _array(layer.bias)) for layer in (net.fc1, net.fc2)]
    v = [np.zeros((2, *shape)) for shape in ((32, 24, 24), (64, 8, 8), (128,), (3,))]
    expected, total = np.zeros((2, 3)), np.zeros((2, 3))
    rates = np.zeros(4)
    for step in x.numpy():
        signal = step
        for index, (kernel, bias) in enumerate(kernels):
            current = (_windows(signal) @ kernel.T + bias).transpose(0, 3, 1, 2)
            signal, v[index] = _lif(v[index], current, 0.8)
            rates[index] += signal.mean() / 4
            signal = _pool(signal)
        signal = signal.reshape(2, -1)
        for index, (weight, bias) in enumerate(dense, start=2):
            signal, v[index] = _lif(v[index], signal @ weight.T + bias, 0.8)
            rates[index] += signal.mean() / 4
        expected += signal
        total += v[-1]
    assert (rates > 0.0).all() and (rates < 1.0).all()
    np.testing.assert_array_equal(counts.detach().numpy(), expected)
    np.testing.assert_allclose(membrane.detach().numpy(), total, atol=1e-5)


@pytest.mark.parametrize(
    "surrogate",
    [atan_surrogate, fast_sigmoid, sigmoid_surrogate, straight_through, superspike, triangular],
)
def test_a_layer_is_trained_with_the_slope_of_its_surrogate(
    surrogate: Callable[..., torch.Tensor],
) -> None:
    """The gradient of a weight is the slope at the threshold distance times the input."""
    torch.manual_seed(6)
    net = SpikingNet(4, 9, 3, n_layers=0, surrogate_fn=surrogate).double()
    x = torch.randn(1, 5, 4, dtype=torch.float64)

    counts, _ = net(x)
    (layer,) = _dense(net)
    gradient = torch.autograd.grad(counts.sum(), layer.weight)[0]

    distance = (layer(x[0]) - 1.0).detach().requires_grad_()
    slope = torch.autograd.grad(surrogate(distance).sum(), distance)[0]
    assert slope.abs().sum() > 0
    torch.testing.assert_close(gradient, slope.T @ x[0])


@pytest.mark.parametrize(
    ("build", "shape", "cells"),
    [
        (lambda **k: SpikingNet(12, [8, 6], 4, **k), (6, 3, 12), 3),
        (lambda **k: ConvSpikingNet(4, **k), (3, 2, 1, 28, 28), 4),
    ],
)
def test_every_parameter_of_a_network_is_trained(
    build: Callable[..., torch.nn.Module], shape: tuple[int, ...], cells: int
) -> None:
    """Weights, biases, decays, thresholds and the input receive a gradient."""
    torch.manual_seed(0)
    net = build(learn_beta=True, learn_threshold=True)
    with torch.no_grad():
        for name, parameter in net.named_parameters():
            if name.endswith("weight"):
                parameter.mul_(4.0)
    x = torch.rand(shape, requires_grad=True)

    counts, membrane = net(x)
    (counts.sum() + membrane.square().sum()).backward()

    parameters: dict[str, Any] = dict(net.named_parameters())
    for kind in ("weight", "bias", "_beta_logit", "_threshold_log"):
        assert sum(name.endswith(kind) for name in parameters) == cells
    assert [name for name, p in parameters.items() if p.grad is None or not p.grad.any()] == []
    assert x.grad is not None and x.grad.flatten(1).any(dim=1)[:-1].all()
    assert len(list(build().parameters())) == 2 * cells


def test_every_cell_of_a_network_uses_the_given_surrogate() -> None:
    """The function of the caller sees the distance of each layer from its threshold."""
    seen: list[tuple[int, ...]] = []

    def surrogate(distance: torch.Tensor) -> torch.Tensor:
        seen.append(tuple(distance.shape))
        return atan_surrogate(distance)

    SpikingNet(4, [7, 5], 3, surrogate_fn=surrogate)(torch.rand(1, 2, 4))
    ConvSpikingNet(3, surrogate_fn=surrogate)(torch.rand(1, 2, 1, 28, 28))

    assert seen == [(2, 7), (2, 5), (2, 3), (2, 32, 24, 24), (2, 64, 8, 8), (2, 128), (2, 3)]


@pytest.mark.parametrize(
    ("hidden", "layers", "message"),
    [
        (True, 2, "n_hidden must be a width"),
        (0, 1, "hidden layer 0 width must be a positive integer, got 0"),
        ([4, -1], 2, "hidden layer 1 width must be a positive integer, got -1"),
        ([4, True], 2, "hidden layer 1 width must be a positive integer, got True"),
        ([4, 2.5], 2, "hidden layer 1 width must be a positive integer, got 2.5"),
        ([4, 5, 6], 1, "n_hidden names 3 hidden layers but n_layers is 1"),
        (4, -1, "n_layers must not be negative, got -1"),
    ],
)
def test_a_layer_width_that_cannot_be_built_is_refused(
    hidden: Any, layers: int, message: str
) -> None:
    """Widths are positive integers and agree with the number of layers."""
    with pytest.raises(ValueError, match=message):
        SpikingNet(4, hidden, 3, n_layers=layers)
