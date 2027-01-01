# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Spike encoder tests

"""Rate, latency and delta encoding compared with their definitions."""

from __future__ import annotations

import math
from collections.abc import Callable
from fractions import Fraction

import pytest

pytest.importorskip("torch")

import torch

from sc_neurocore.training import delta_encode, latency_encode, rate_encode


@pytest.mark.parametrize("shape", [(), (7,), (2, 3), (2, 1, 4)])
def test_time_is_the_first_axis_and_every_value_is_a_spike_or_none(shape: tuple[int, ...]) -> None:
    """All encoders return single-precision zeros and ones on the axes of their input."""
    torch.manual_seed(1)
    x = torch.rand(shape)
    signal = torch.rand(5, *shape)

    for spikes, expected in (
        (rate_encode(x, 5), (5, *shape)),
        (latency_encode(x, 5), (5, *shape)),
        (delta_encode(signal, 0.3), (5, *shape)),
    ):
        assert (spikes.shape, spikes.dtype) == (expected, torch.float32)
        assert bool(((spikes == 0) | (spikes == 1)).all())


def test_a_spike_rate_is_the_input_value() -> None:
    """Over n steps the rate lies within five standard errors; clamped ends are exact."""
    torch.manual_seed(2)
    n = 40_000
    p = torch.tensor([0.1, 0.5, 0.9])

    rates = rate_encode(p, n).mean(dim=0)
    ends = rate_encode(torch.tensor([0.0, -0.5, 1.0, 1.5]), 1000).mean(dim=0)

    assert bool(((rates - p).abs() < 5 * (p * (1 - p) / n).sqrt()).all())
    assert ends.tolist() == [0.0, 0.0, 1.0, 1.0]


def test_the_spikes_of_different_steps_and_values_are_independent() -> None:
    """Neither neighbouring steps nor neighbouring values share their random numbers."""
    torch.manual_seed(3)
    n = 40_000

    spikes = rate_encode(torch.full((2,), 0.5), n)

    joint = torch.stack(
        [(spikes[1:, 0] * spikes[:-1, 0]).mean(), (spikes[:, 0] * spikes[:, 1]).mean()]
    )
    assert bool(((joint - 0.25).abs() < 5 * math.sqrt(0.25 * 0.75 / n)).all())


@pytest.mark.parametrize(("steps", "tau"), [(20, 5.0), (8, 8.0), (3, 5.0), (1, 4.0), (30, 12.5)])
def test_a_value_spikes_once_in_the_step_of_its_latency(steps: int, tau: float) -> None:
    """Each value in the grid has one spike at floor(tau (1 - x)) or in the last step."""
    values = [0.0, 0.03, 0.27, 0.5, 0.61, 0.93, 1.0]

    spikes = latency_encode(torch.tensor(values, dtype=torch.float64), steps, tau)

    expected = [min(math.floor(tau * (1.0 - max(x, 1e-6))), steps - 1) for x in values]
    assert spikes.sum(dim=0).tolist() == [1.0] * len(values)
    assert spikes.argmax(dim=0).tolist() == expected
    assert expected == sorted(expected, reverse=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("steps", [1, 7])
def test_a_finite_spread_keeps_one_spike_per_input(dtype: torch.dtype, steps: int) -> None:
    """Even a spread beyond single precision puts a full input in step zero."""
    values = torch.tensor([[1.0, 0.5], [0.0, 1.5]], dtype=dtype)
    spikes = latency_encode(values, steps, tau=1e42)
    assert spikes.sum(0).tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert spikes.argmax(0).tolist() == [[0, steps - 1], [steps - 1, 0]]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_spread_in_whole_steps_agrees_with_its_float_value(dtype: torch.dtype) -> None:
    """A long positive spread has the same unit and spike times in either notation."""
    values = torch.tensor([[1.0, 0.75], [0.0, 0.25]], dtype=dtype)
    reference = latency_encode(values, 7, tau=1e20)
    actual = latency_encode(values, 7, tau=10**20)

    assert torch.equal(actual, reference)
    assert actual.sum(0).tolist() == [[1.0, 1.0], [1.0, 1.0]]
    assert actual.argmax(0).tolist() == [[0, 6], [6, 6]]


def test_the_last_step_survives_rounding_of_a_long_window() -> None:
    """The last valid index rounds up to the window length in single precision."""
    steps = 2**24 + 4
    spikes = latency_encode(torch.tensor(0.25), steps, tau=1e20)
    assert spikes[-1].item() == 1.0
    assert torch.count_nonzero(spikes).item() == 1


def test_the_latency_of_a_value_outside_the_range_is_that_of_the_nearer_end() -> None:
    """Values beyond zero and one are clamped, also for integers and half precision."""
    ends = latency_encode(torch.tensor([-3.0, 0.0, 1.0, 7.0]), 9, tau=6.0).argmax(dim=0)

    assert ends.tolist() == [5, 5, 0, 0]
    assert latency_encode(torch.tensor([0, 1]), 9, tau=6.0).argmax(dim=0).tolist() == [5, 0]
    half = torch.tensor([0.0, 1.0], dtype=torch.float16)
    assert latency_encode(half, 9, tau=6.0).argmax(dim=0).tolist() == [5, 0]


def test_a_change_in_either_direction_spikes_in_the_step_that_shows_it() -> None:
    """Only a change beyond the threshold spikes, and the first step never does."""
    signal = torch.tensor([[3.0, 0.0], [3.0, 0.5], [4.0, 1.0], [4.0, 1.6], [2.0, 1.6]])

    spikes = delta_encode(signal, threshold=0.5)

    assert spikes.tolist() == [[0, 0], [0, 0], [1, 0], [0, 1], [1, 0]]
    assert delta_encode(torch.zeros(3, 2), threshold=0.0).sum() == 0


@pytest.mark.parametrize("dtype", [torch.uint8, torch.int16, torch.int64])
def test_a_falling_integer_signal_does_not_wrap_around(dtype: torch.dtype) -> None:
    """A fall from 5 to 0 is a change of 5, whatever the integer type."""
    signal = torch.tensor([5, 0, 0, 200 if dtype == torch.uint8 else -200], dtype=dtype)

    assert delta_encode(signal, threshold=10).tolist() == [0, 0, 0, 1]
    assert delta_encode(signal, threshold=4).tolist() == [0, 1, 0, 1]


def test_large_integers_and_booleans_are_compared_exactly() -> None:
    """A step of one is seen beside 2**40, and a boolean signal spikes when it flips."""
    large = torch.tensor([2**40, 2**40 + 1, 2**40 + 1])

    assert delta_encode(large, threshold=0.5).tolist() == [0, 1, 0]
    assert delta_encode(torch.tensor([False, True, True, False])).tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize(
    "threshold", [0.1, 1.0, 2.0**24, 2.0**63, math.nextafter(2.0**64, 0.0), 2.0**64]
)
def test_integer_transitions_use_the_exact_distance(threshold: float) -> None:
    """Compare both directions at the sign boundary and the full width with Python integers."""
    types = [torch.int32, torch.int64]
    if hasattr(torch, "uint64"):
        types.append(torch.uint64)
    for dtype in types:
        limits = torch.iinfo(dtype)
        levels = [limits.min, 0, 2**24, 2**24 + 1, limits.max - 1, limits.max]
        pairs = [(a, b) for a in levels for b in levels]
        samples = torch.tensor(pairs, dtype=dtype).T
        spikes = delta_encode(samples, threshold)
        assert spikes.shape == samples.shape
        assert spikes.dtype == torch.float32
        assert spikes[0].tolist() == [0.0] * len(pairs)
        assert spikes[1].tolist() == [float(abs(a - b) > threshold) for a, b in pairs]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize(
    "threshold",
    [
        0.0,
        0.1,
        math.nextafter(1.0, 0.0),
        1.0,
        math.nextafter(1.0 + 2.0**-25, 1.0),
        1.0 + 2.0**-25,
        math.nextafter(1.0 + 2.0**-25, 2.0),
        2.0**128,
        2.0**129,
    ],
)
def test_floating_changes_respect_the_strict_threshold(
    dtype: torch.dtype, threshold: float
) -> None:
    """Use exact fractions of the recorded samples, including rounding ties and both signs."""
    largest = torch.finfo(dtype).max
    samples = torch.tensor(
        [
            [0.0, 0.0, 1.0, 1.0, 1.0, largest, -largest, -0.5],
            [1.0, 0.1, -(2.0**-25), -(2.0**-54), 2.0**-54, -largest, 0.0, -0.25],
        ],
        dtype=dtype,
    )
    signal = torch.cat((samples, samples[:1]))
    left, right = samples.tolist()
    expected = [
        float(abs(Fraction(a) - Fraction(b)) > Fraction(threshold))
        for a, b in zip(left, right, strict=True)
    ]

    spikes = delta_encode(signal, threshold=threshold)

    assert spikes.dtype == torch.float32
    assert spikes.shape == signal.shape
    assert not spikes[0].any()
    assert spikes[1].tolist() == spikes[2].tolist() == expected


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32, torch.float64])
def test_whole_threshold_keeps_the_last_count_beyond_double_precision(dtype: torch.dtype) -> None:
    """A threshold ending in one lies strictly between two consecutive distance limits."""
    samples = torch.tensor([[2**53] * 3, [-0.5, -1.0, -1.5]], dtype=dtype)
    spikes = delta_encode(samples, threshold=2**53 + 1)
    assert spikes[1].tolist() == [0.0, 0.0, 1.0]


def test_integer_events_keep_empty_and_single_step_batches() -> None:
    """A missing predecessor cannot produce a spike."""
    for count in (0, 1):
        signal = torch.ones((count, 3, 2), dtype=torch.int64)
        spikes = delta_encode(signal)
        assert spikes.shape == signal.shape
        assert not spikes.any()


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_a_value_that_is_no_number_is_refused(bad: float) -> None:
    """A NaN would be the strongest input of one encoder and silence in the others."""
    x = torch.tensor([0.5, bad])
    encoders: tuple[Callable[[], torch.Tensor], ...] = (
        lambda: rate_encode(x, 4),
        lambda: latency_encode(x, 4),
        lambda: delta_encode(x),
    )

    for encode in encoders:
        with pytest.raises(ValueError, match="x must hold finite values only"):
            encode()


@pytest.mark.parametrize("steps", [0, -1])
def test_a_window_without_a_step_is_refused(steps: int) -> None:
    """An empty window would lose every value."""
    for encode in (rate_encode, latency_encode):
        with pytest.raises(ValueError, match=f"n_timesteps must be at least 1, got {steps}"):
            encode(torch.ones(2), steps)


@pytest.mark.parametrize("bad", [0.0, -5.0, math.nan, math.inf])
def test_a_spread_that_orders_nothing_is_refused(bad: float) -> None:
    """Such a tau would put every value into the same step."""
    with pytest.raises(ValueError, match="tau must be positive and finite"):
        latency_encode(torch.ones(2), 4, tau=bad)


@pytest.mark.parametrize("bad", [-0.1, math.nan, math.inf])
def test_a_threshold_that_compares_nothing_is_refused(bad: float) -> None:
    """A constant signal would spike below zero, and nothing at all beyond the others."""
    with pytest.raises(ValueError, match="threshold must be finite and not negative"):
        delta_encode(torch.ones(2), threshold=bad)
