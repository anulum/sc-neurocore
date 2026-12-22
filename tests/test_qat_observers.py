# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Quantisation observer tests

"""Check the ranges, the scales and the rounding of the quantisation observers."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("torch")
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from sc_neurocore.qat import MinMaxObserver, PerChannelMinMaxObserver, fake_quantize

Observer = MinMaxObserver | PerChannelMinMaxObserver
BOTH = pytest.mark.parametrize("observer", [MinMaxObserver, PerChannelMinMaxObserver])
VALUES = st.lists(st.floats(-1e3, 1e3, width=32), min_size=1, max_size=12)


def _matrix() -> torch.Tensor:
    return torch.tensor([[-4.0, 0.5, 2.0], [0.0, 1.0, 3.0]])


@pytest.mark.parametrize(
    ("n_bits", "unsigned", "bounds"),
    [
        (2, False, (-2, 1)),
        (4, False, (-8, 7)),
        (8, False, (-128, 127)),
        (24, False, (-8388608, 8388607)),
        (2, True, (0, 3)),
        (8, True, (0, 255)),
        (24, True, (0, 16777215)),
    ],
)
def test_values_beyond_the_grid_take_its_last_code(
    n_bits: int, unsigned: bool, bounds: tuple[int, int]
) -> None:
    """With a step of one the outermost results are the bounds of the integer grid."""
    far = torch.tensor([-1e9, 1e9])
    result = fake_quantize(
        far, torch.tensor(1.0), torch.tensor(0.0), n_bits=n_bits, unsigned=unsigned
    )
    assert tuple(result.tolist()) == bounds


@pytest.mark.parametrize(("n_bits", "message"), [(1, ">= 2, got 1"), (25, "<= 24, got 25")])
def test_a_width_without_a_usable_grid_is_refused(n_bits: int, message: str) -> None:
    """One bit has no signed grid, and a float32 number cannot hold codes of 25 bits."""
    with pytest.raises(ValueError, match=message):
        MinMaxObserver(n_bits)
    with pytest.raises(ValueError, match=message):
        PerChannelMinMaxObserver(n_bits)
    with pytest.raises(ValueError, match=message):
        fake_quantize(torch.ones(1), torch.ones(1), torch.zeros(1), n_bits=n_bits, unsigned=False)


@pytest.mark.parametrize("unsigned", [False, True])
@pytest.mark.parametrize("n_bits", [2, 4, 8])
def test_the_rounding_is_that_of_pytorch(n_bits: int, unsigned: bool) -> None:
    """PyTorch's own simulated quantisation gives the same values, per tensor and per channel."""
    torch.manual_seed(3)
    x = torch.randn(5, 40) * 3.0
    low, high = (0, 2**n_bits - 1) if unsigned else (-(2 ** (n_bits - 1)), 2 ** (n_bits - 1) - 1)
    zero = (low + high) // 2
    scales = torch.tensor([0.05, 0.1, 0.3, 0.7, 1.5])
    zeros = torch.full((5,), zero, dtype=torch.int32)

    one = fake_quantize(x, scales[2], zeros[2], n_bits=n_bits, unsigned=unsigned)
    each = fake_quantize(x, scales[:, None], zeros[:, None], n_bits=n_bits, unsigned=unsigned)

    reference = torch.fake_quantize_per_tensor_affine(x, float(scales[2]), zero, low, high)
    torch.testing.assert_close(one, reference)
    reference = torch.fake_quantize_per_channel_affine(x, scales, zeros, 0, low, high)
    torch.testing.assert_close(each, reference)


@pytest.mark.parametrize("scale", [0.0, -1.0, math.nan])
def test_a_scale_that_is_not_positive_is_refused(scale: float) -> None:
    """A scale of zero would divide by zero, a negative one would turn the grid round."""
    with pytest.raises(ValueError, match="every scale must be positive"):
        fake_quantize(
            torch.ones(2), torch.tensor([1.0, scale]), torch.zeros(2), n_bits=8, unsigned=False
        )


def test_the_range_grows_with_every_tensor() -> None:
    """The observer keeps the outermost values of all tensors and returns each unchanged."""
    observer = MinMaxObserver(8)
    first, second = torch.tensor([-1.0, 2.0]), torch.tensor([-3.0, 1.0])
    assert observer.observe(first) is first and observer.observe(second) is second
    observer.observe(torch.zeros(2))
    assert (observer.min_val.item(), observer.max_val.item()) == (-3.0, 2.0)


def test_the_range_of_each_channel_grows_on_its_own() -> None:
    """Each channel keeps its own outermost values."""
    observer = PerChannelMinMaxObserver(8)
    first, second = torch.zeros(3, 4), torch.tensor([[5.0, 4.0], [0.0, 0.0], [-2.0, -1.0]])
    assert observer.observe(first) is first and observer.observe(second) is second
    assert observer.min_vals.tolist() == [0.0, 0.0, -2.0]
    assert observer.max_vals.tolist() == [5.0, 0.0, 0.0]


@pytest.mark.parametrize(
    ("symmetric", "unsigned", "scale", "zero_point"),
    [
        (True, False, 4.0 / 127, 0.0),
        (False, False, 6.0 / 255, 42.0),
        (False, True, 6.0 / 255, 170.0),
    ],
)
def test_scale_and_zero_point_follow_from_the_range(
    symmetric: bool, unsigned: bool, scale: float, zero_point: float
) -> None:
    """The scales are those worked out by hand for a range from -4 to 2 and eight bits."""
    observer = MinMaxObserver(8, symmetric=symmetric, unsigned=unsigned)
    observer.observe(torch.tensor([-4.0, 2.0]))
    found = observer.calculate_qparams()
    assert [value.shape for value in found] == [torch.Size([])] * 2
    assert found[0].item() == pytest.approx(scale)
    assert found[1].item() == zero_point


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_zero_belongs_to_every_range(sign: float) -> None:
    """A tensor from 2 to 5 is quantised over 0 to 5, so that zero stays exactly zero."""
    observer = MinMaxObserver(8, symmetric=False)
    observer.observe(sign * torch.tensor([2.0, 5.0]))
    scale, _ = observer.calculate_qparams()
    assert scale.item() == pytest.approx(5.0 / 255)
    assert observer.quantize(torch.zeros(1)).item() == 0.0


@pytest.mark.parametrize("ch_axis", [0, 1, -1])
def test_each_channel_has_the_scale_of_its_own_tensor(ch_axis: int) -> None:
    """A channel is quantised as an observer of that channel alone would do it."""
    x = _matrix()
    observer = PerChannelMinMaxObserver(4, ch_axis=ch_axis, symmetric=False)
    observer.observe(x)
    scale, zero_point = observer.calculate_qparams()
    channels = zip(x.unbind(ch_axis), observer.quantize(x).unbind(ch_axis), strict=True)

    for index, (channel, quantised) in enumerate(channels):
        single = MinMaxObserver(4, symmetric=False)
        single.observe(channel)
        assert single.calculate_qparams() == (scale[index], zero_point[index])
        assert torch.equal(single.quantize(channel), quantised)


def test_a_vector_has_one_value_for_each_channel() -> None:
    """A bias is a tensor of one axis; each of its values is a channel."""
    observer = PerChannelMinMaxObserver(8)
    bias = torch.tensor([-1.0, 0.5, 3.0])
    observer.observe(bias)
    torch.testing.assert_close(observer.quantize(bias), bias)


def test_channels_of_unequal_size_gain_from_their_own_scale() -> None:
    """One scale for both channels erases the small one, two scales keep it."""
    x = torch.stack([torch.linspace(-0.1, 0.1, 32), torch.linspace(-10, 10, 32)])
    each, one = PerChannelMinMaxObserver(4), MinMaxObserver(4)
    each.observe(x)
    one.observe(x)
    assert one.quantize(x)[0].abs().max().item() == 0.0
    assert (each.quantize(x)[0] - x[0]).abs().max().item() <= 0.1 / 7 / 2 + 1e-6


@given(values=VALUES, n_bits=st.integers(2, 12), symmetric=st.booleans())
@settings(max_examples=60, deadline=None)
def test_a_value_inside_the_range_moves_by_half_a_step(
    values: list[float], n_bits: int, symmetric: bool
) -> None:
    """No observed value is moved by more than half a step, and twice is the same as once."""
    x = torch.tensor(values)
    observer = MinMaxObserver(n_bits, symmetric=symmetric)
    observer.observe(x)
    scale, zero_point = observer.calculate_qparams()
    once = observer.quantize(x)

    # An affine zero point is rounded too, which moves an end by another half step.
    steps = 0.5 if symmetric else 1.0
    assert bool(((once - x).abs() <= scale * (steps + 1e-3) + 1e-4).all())
    assert zero_point.item() == round(zero_point.item())
    torch.testing.assert_close(observer.quantize(once), once)


@BOTH
@pytest.mark.parametrize("symmetric", [True, False])
def test_a_tensor_of_zeros_stays_zero(observer: type[Observer], symmetric: bool) -> None:
    """A range without width gets the scale of the smallest width."""
    made = observer(8, symmetric=symmetric, eps=1e-3)
    zeros = torch.zeros(2, 3)
    made.observe(zeros)
    scale, _ = made.calculate_qparams()
    assert scale.flatten()[0].item() == pytest.approx(1e-3 / (127 if symmetric else 255))
    assert torch.equal(made.quantize(zeros), zeros)


@pytest.mark.parametrize("symmetric", [True, False])
def test_small_values_keep_the_full_resolution(symmetric: bool) -> None:
    """A range of 1e-7 is resolved as finely as a range of one."""
    x = torch.linspace(0.0, 1e-7, 11)
    observer = MinMaxObserver(8, symmetric=symmetric)
    observer.observe(x)
    assert (observer.quantize(x) - x).abs().max().item() <= 1e-7 / 127


@BOTH
@pytest.mark.parametrize("eps", [0.0, -1e-8, math.nan, math.inf])
def test_a_smallest_width_that_is_not_positive_is_refused(
    observer: type[Observer], eps: float
) -> None:
    """Without a positive width a tensor of zeros has no scale."""
    with pytest.raises(ValueError, match="eps must be positive and finite"):
        observer(8, eps=eps)


@BOTH
def test_a_symmetric_unsigned_grid_refuses_negative_values(observer: type[Observer]) -> None:
    """The grid starts at zero; it would turn every negative value into zero."""
    made = observer(8, unsigned=True)
    made.observe(_matrix().clamp(min=0.0))
    scale, zero_point = made.calculate_qparams()
    assert scale.max().item() == pytest.approx(3.0 / 255) and not zero_point.any()
    made.observe(_matrix())
    with pytest.raises(ValueError, match="cannot hold the negative values"):
        made.quantize(_matrix())


@BOTH
def test_observed_weights_leave_no_graph(observer: type[Observer]) -> None:
    """The range of a trained weight takes no part in its gradient."""
    made = observer(8)
    made.observe(torch.nn.Parameter(_matrix()))
    assert not any(part.requires_grad for part in made.calculate_qparams())


@BOTH
@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_a_tensor_without_a_range_is_refused(observer: type[Observer], value: float) -> None:
    """NaN, infinity and an empty tensor leave the observed range as it was."""
    made = observer(8)
    made.observe(_matrix())
    before = [scale.clone() for scale in made.calculate_qparams()]
    for wrong in (torch.tensor([[1.0, value], [0.0, 0.0]]), torch.empty(2, 0)):
        with pytest.raises(ValueError, match="must hold finite values and must not be empty"):
            made.observe(wrong)
    assert all(torch.equal(*pair) for pair in zip(before, made.calculate_qparams(), strict=True))


@BOTH
def test_scales_need_an_observation(observer: type[Observer]) -> None:
    """An observer that has seen nothing has no scale."""
    with pytest.raises(RuntimeError, match="before any observation"):
        observer(8).calculate_qparams()


def test_another_number_of_channels_is_refused() -> None:
    """One channel would otherwise be spread over all observed ones."""
    observer = PerChannelMinMaxObserver(8)
    observer.observe(_matrix())
    for call in (observer.observe, observer.quantize):
        with pytest.raises(ValueError, match="the tensor has 1 channels, the observed range 2"):
            call(torch.ones(1, 3))


@BOTH
def test_a_calibration_can_be_stored_and_loaded(observer: type[Observer]) -> None:
    """A new observer, alone or inside a model, takes the range from the state."""
    calibrated = observer(8)
    calibrated.observe(_matrix())
    model = torch.nn.Sequential(torch.nn.Identity(), observer(8))

    model.load_state_dict(torch.nn.Sequential(torch.nn.Identity(), calibrated).state_dict())

    restored = model[1]
    assert isinstance(restored, observer)
    assert torch.equal(restored.quantize(_matrix()), calibrated.quantize(_matrix()))


def test_loading_reports_a_missing_range() -> None:
    """A state without the ranges is refused like that of any other module."""
    with pytest.raises(RuntimeError, match="Missing key"):
        PerChannelMinMaxObserver(8).load_state_dict({})
