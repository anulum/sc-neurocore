# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Learned step size quantiser tests

"""Check the learned-step quantiser against the equations of Esser et al. (2020)."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.qat import LSQLinear, LSQQuantizer


def _quantiser(n_bits: int, step: float) -> LSQQuantizer:
    """Build a quantiser whose single step has been learned."""
    quantiser = LSQQuantizer(n_bits)
    quantiser(torch.ones(1))
    with torch.no_grad():
        quantiser.step.fill_(step)
    return quantiser


def _train(layer: LSQLinear, epochs: int = 300) -> float:
    """Fit a layer to a random linear map and return the last loss."""
    torch.manual_seed(5)
    x = torch.randn(64, layer.linear.in_features)
    y = x @ torch.randn(layer.linear.in_features, layer.linear.out_features)
    optimiser = torch.optim.Adam(layer.parameters(), lr=0.05)
    for _ in range(epochs):
        optimiser.zero_grad()
        loss = ((layer(x) - y) ** 2).mean()
        torch.autograd.backward(loss)
        optimiser.step()
    return float(loss.detach())


@pytest.mark.parametrize("n_bits", [2, 3, 4, 8, 16, 24])
def test_results_are_multiples_of_the_step_inside_the_signed_grid(n_bits: int) -> None:
    """Every weight takes the nearest multiple of the step, the far ones the last."""
    step = 0.25
    quantiser = _quantiser(n_bits, step)
    low, high = -(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1
    assert (quantiser.qmin, quantiser.qmax) == (low, high)
    weights = torch.tensor([-1e9, -0.3, 0.0, 0.1, 0.2, 1e9])
    codes = [low, -1, 0, 0, 1, high]
    assert quantiser(weights).tolist() == [code * step for code in codes]


@pytest.mark.parametrize(("n_bits", "message"), [(1, ">= 2, got 1"), (25, "<= 24, got 25")])
def test_a_width_without_a_usable_grid_is_refused(n_bits: int, message: str) -> None:
    """One bit has no signed grid, and a float32 number cannot hold codes of 25 bits."""
    with pytest.raises(ValueError, match=message):
        LSQQuantizer(n_bits)


@pytest.mark.parametrize("count", [None, 0, -1])
def test_steps_for_channels_need_their_count(count: int | None) -> None:
    """The quantiser has to know how many steps it learns."""
    with pytest.raises(ValueError, match="requires num_channels of at least 1"):
        LSQQuantizer(4, per_channel=True, num_channels=count)


@pytest.mark.parametrize(
    ("ratio", "to_step", "to_value"),
    [
        (-9.0, -4.0, 0.0),
        (-4.0, -4.0, 0.0),
        (-3.75, -0.25, 1.0),
        (-0.375, 0.375, 1.0),
        (0.0, 0.0, 1.0),
        (1.25, -0.25, 1.0),
        (2.875, 0.125, 1.0),
        (3.0, 3.0, 0.0),
        (7.0, 3.0, 0.0),
    ],
)
def test_the_gradients_are_those_of_the_paper(
    ratio: float, to_step: float, to_value: float
) -> None:
    """Equation 3 for the step and equation 5 for the value, the ends of the grid included."""
    quantiser = _quantiser(3, 0.5)
    value = torch.tensor([ratio * 0.5], requires_grad=True)
    gradients = torch.autograd.grad(quantiser(value), (quantiser.step, value), torch.tensor([2.0]))
    # The scale of section 2.2 for one weight and a largest code of three.
    assert gradients[0].item() == pytest.approx(2.0 * to_step / math.sqrt(3.0))
    assert gradients[1].item() == 2.0 * to_value


@pytest.mark.parametrize("ch_axis", [None, 0, 1, -1])
def test_the_gradient_of_each_step_sums_its_own_weights(ch_axis: int | None) -> None:
    """Automatic differentiation of the equations gives the same gradients for a matrix."""
    torch.manual_seed(1)
    weights = (torch.randn(4, 6) * 2.0).requires_grad_(True)
    arriving = torch.randn(4, 6)
    channels = None if ch_axis is None else weights.shape[ch_axis]
    quantiser = LSQQuantizer(
        3, per_channel=ch_axis is not None, ch_axis=ch_axis or 0, num_channels=channels
    )
    found = torch.autograd.grad(quantiser(weights), (quantiser.step, weights), arriving)

    step = quantiser.step.detach().clone().requires_grad_(True)
    shaped = step.reshape({None: [], 0: [-1, 1], 1: [1, -1], -1: [1, -1]}[ch_axis])
    clipped = (weights / shaped).clamp(-4, 3)
    result = (clipped + (clipped.round() - clipped).detach()) * shaped
    expected = torch.autograd.grad(result, (step, weights), arriving)

    scale = 1.0 / math.sqrt(3 * weights.numel() / step.numel())
    torch.testing.assert_close(found[0], expected[0] * scale)
    torch.testing.assert_close(found[1], expected[1])


def test_the_first_weights_set_the_step() -> None:
    """The step starts at twice the mean magnitude over the root of the largest code."""
    quantiser = LSQQuantizer(4)
    quantiser(torch.tensor([-1.0, 0.0, 2.0]))
    assert quantiser.step.shape == torch.Size([])
    assert quantiser.step.item() == pytest.approx(2.0 * 1.0 / math.sqrt(7.0))
    quantiser(torch.tensor([100.0]))
    assert quantiser.step.item() == pytest.approx(2.0 / math.sqrt(7.0))


@pytest.mark.parametrize("ch_axis", [0, 1, -1])
def test_each_channel_sets_its_own_step(ch_axis: int) -> None:
    """The step of a channel does not depend on the size of the others."""
    rows = torch.tensor([[0.01, -0.03], [1.0, 1.0], [100.0, 300.0]])
    quantiser = LSQQuantizer(4, per_channel=True, ch_axis=ch_axis, num_channels=3)
    quantiser(rows if ch_axis == 0 else rows.T)
    expected = torch.tensor([0.02, 1.0, 200.0]) * 2.0 / math.sqrt(7.0)
    torch.testing.assert_close(quantiser.step.detach(), expected)


def test_only_a_channel_without_a_step_gets_a_new_one() -> None:
    """Weights of zero give a step of zero, which later weights replace; other steps stay."""
    quantiser = LSQQuantizer(4, per_channel=True, num_channels=2)
    quantiser(torch.tensor([[0.0, 0.0], [1.0, 3.0]]))
    assert quantiser.step.tolist() == pytest.approx([0.0, 4.0 / math.sqrt(7.0)])
    quantiser(torch.tensor([[2.0, -4.0], [100.0, 100.0]]))
    assert quantiser.step.tolist() == pytest.approx([6.0 / math.sqrt(7.0), 4.0 / math.sqrt(7.0)])


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_weights_without_a_mean_set_no_step(value: float) -> None:
    """NaN, infinity and an empty tensor are refused; the next weights still set the step."""
    quantiser = LSQQuantizer(4)
    for wrong in (torch.tensor([1.0, value]), torch.empty(0)):
        with pytest.raises(ValueError, match="weights that are finite and not empty"):
            quantiser(wrong)
    quantiser(torch.ones(3))
    assert quantiser.step.item() == pytest.approx(2.0 / math.sqrt(7.0))


def test_a_learned_step_quantises_an_empty_tensor_to_itself() -> None:
    """A layer without weights is no error once there is a step."""
    assert _quantiser(4, 0.5)(torch.empty(0, 3)).shape == (0, 3)


def test_another_number_of_channels_is_refused() -> None:
    """One row would otherwise be repeated for every step."""
    quantiser = LSQQuantizer(4, per_channel=True, num_channels=5)
    for call in (quantiser, quantiser.integer_weights):
        with pytest.raises(ValueError, match="the weights have 1 channels, the quantiser 5"):
            call(torch.ones(1, 8))


@given(
    values=st.lists(st.floats(-50, 50, width=32), min_size=1, max_size=10),
    step=st.sampled_from([-0.5, 0.0, 1e-12, 0.03, 0.25, 4.0]),
    n_bits=st.integers(2, 10),
)
@settings(max_examples=80, deadline=None)
def test_codes_times_step_are_the_forward_result(
    values: list[float], step: float, n_bits: int
) -> None:
    """What the hardware gets is what the training saw, for an invalid step as well."""
    weights = torch.tensor(values)
    quantiser = _quantiser(n_bits, step)
    trained = quantiser(weights)
    codes, exported = quantiser.integer_weights(weights)

    assert codes.dtype == torch.int32 and not exported.requires_grad
    assert exported.item() > 0.0
    assert quantiser.qmin <= int(codes.min()) and int(codes.max()) <= quantiser.qmax
    assert torch.equal(codes * exported, trained)
    if step >= 0.03:
        inside = (weights / step > quantiser.qmin) & (weights / step < quantiser.qmax)
        assert bool(((trained - weights).abs() <= step / 2 * (1 + 1e-4))[inside].all())


def test_each_channel_is_exported_with_its_step() -> None:
    """The exported steps keep one axis, whatever the axis of the channels is."""
    weights = torch.tensor([[-0.1, 0.0, 0.3], [0.4, 0.0, 0.6]])
    quantiser = LSQQuantizer(4, per_channel=True, ch_axis=1, num_channels=3)
    codes, step = quantiser.integer_weights(weights)
    assert step.shape == (3,)
    assert codes[:, 1].tolist() == [0, 0] and int(codes.count_nonzero()) == 4
    assert torch.equal(codes * step, quantiser(weights))


@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_a_network_that_diverged_has_no_codes(value: float) -> None:
    """Neither a weight nor a step becomes an integer and no bias is exported if not finite."""
    message = "integer codes need weights and a step size that are finite"
    with pytest.raises(ValueError, match=message):
        _quantiser(4, 0.5).integer_weights(torch.tensor([1.0, value]))
    with pytest.raises(ValueError, match=message):
        _quantiser(4, value).integer_weights(torch.ones(2))
    layer = LSQLinear(8, 5)
    with torch.no_grad():
        layer.linear.bias[2] = value
    with pytest.raises(ValueError, match="only finite values can be exported"):
        layer.export_quantized()


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("per_channel", [True, False])
def test_an_exported_layer_computes_what_it_was_trained_to(per_channel: bool, bias: bool) -> None:
    """Codes, steps and bias of a layer that never ran keep its output when it trains on."""
    torch.manual_seed(2)
    layer = LSQLinear(8, 5, n_bits=4, per_channel=per_channel, bias=bias)
    exported = layer.export_quantized()
    x = torch.randn(3, 8)

    assert exported["weight_int"].shape == (5, 8) and int(exported["weight_int"].abs().max()) > 1
    assert exported["step"].shape == ((5,) if per_channel else ())
    assert (exported["n_bits"], exported["per_channel"]) == (4, per_channel)
    assert ("bias" in exported) == bias
    weight = exported["weight_int"] * (
        exported["step"][:, None] if per_channel else exported["step"]
    )
    expected = layer(x).detach()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.add_(1.0)
    output = torch.nn.functional.linear(x, weight, exported.get("bias"))
    torch.testing.assert_close(expected, output)


def test_the_steps_of_the_outputs_are_separate_by_default() -> None:
    """A layer learns one step for every output unless it is told otherwise."""
    assert LSQLinear(8, 5).weight_quant.step.shape == (5,)
    assert LSQLinear(8, 5).weight_quant.n_bits == 8


@pytest.mark.parametrize("start", ["random", "zero", "negative step"])
def test_a_layer_learns_from_every_start(start: str) -> None:
    """Weights of zero and a step below zero leave no output that cannot learn."""
    torch.manual_seed(4)
    layer = LSQLinear(4, 3)
    if start == "zero":
        torch.nn.init.zeros_(layer.linear.weight)
    else:
        layer(torch.ones(1, 4))
    if start == "negative step":
        with torch.no_grad():
            layer.weight_quant.step.fill_(-0.01)
    assert _train(layer) < 0.2
    assert bool((layer.weight_quant.step > 0.0).all())
