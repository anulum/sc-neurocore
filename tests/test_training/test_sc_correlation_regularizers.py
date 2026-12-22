# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Correlation regulariser tests

"""Correlations and their penalties compared with NumPy and with finite differences."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest

pytest.importorskip("torch")

import torch

from sc_neurocore.training import (
    correlation_matrix,
    correlation_penalty,
    estimate_bitstream_statistics,
    pairwise_correlation_penalty,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_matrix_holds_the_pearson_correlation_of_every_pair(dtype: torch.dtype) -> None:
    """Relaxed streams agree with NumPy in the precision they came in."""
    streams = torch.rand(5, 200, dtype=dtype, generator=torch.Generator().manual_seed(1))

    matrix = correlation_matrix(streams)

    assert matrix.dtype == dtype
    expected = np.corrcoef(streams.double().numpy())
    np.testing.assert_allclose(
        matrix.numpy(), expected, atol=1e-6 if dtype.itemsize == 4 else 1e-13
    )
    assert torch.diagonal(matrix).tolist() == [1.0] * 5


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8, torch.int64, torch.float16])
def test_bits_of_any_type_are_correlated(dtype: torch.dtype) -> None:
    """Equal, opposite and orthogonal bit patterns give 1, -1 and 0."""
    bits = torch.tensor([[0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]], dtype=dtype)

    matrix = correlation_matrix(bits)

    assert matrix.dtype == torch.float32
    assert matrix[0].tolist() == [1.0, 1.0, -1.0, 0.0]


@pytest.mark.parametrize("value", [0.0, 0.1, 0.3, 0.7, 1.0])
@pytest.mark.parametrize("length", [7, 100, 1000, 4096])
def test_constant_streams_are_uncorrelated_at_every_value_and_length(
    value: float, length: int
) -> None:
    """The rounded mean of equal values is not taken for a signal."""
    generator = torch.Generator().manual_seed(length)
    streams = torch.stack(
        [
            torch.full((length,), value),
            torch.full((length,), value),
            torch.rand(length, generator=generator),
        ]
    )

    assert torch.equal(correlation_matrix(streams), torch.eye(3))
    assert pairwise_correlation_penalty(streams, threshold=0.0).item() == 0.0
    statistics = estimate_bitstream_statistics(streams)
    assert torch.equal(statistics.correlation, torch.eye(3))
    assert statistics.max_abs_off_diagonal_correlation.item() == 0.0


def test_a_saturated_stream_does_not_break_the_training_step() -> None:
    """A stream of ones gets no gradient, and that of the others stays small."""
    generator = torch.Generator().manual_seed(2)
    streams = torch.stack([torch.ones(64), *torch.rand(2, 64, generator=generator).round()])
    streams.requires_grad_()

    observed = correlation_matrix(streams)[[0, 0, 1], [1, 2, 2]]
    (gradient,) = torch.autograd.grad(correlation_penalty(observed, target=0.3), streams)

    assert observed[:2].tolist() == [0.0, 0.0]
    assert gradient[0].abs().max().item() == 0.0
    assert 0.0 < gradient[1:].abs().max().item() < 1.0


def test_the_smallest_norm_of_a_signal_is_a_parameter() -> None:
    """Variation up to ``eps`` counts as none, variation beyond it is scaled away."""
    pattern = torch.tensor([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 1.0, 1.0]], dtype=torch.float64)
    whole = correlation_matrix(pattern)[0, 1].item()
    assert whole == pytest.approx(1 / math.sqrt(3))

    assert correlation_matrix(1e-3 * pattern, eps=1e-4)[0, 1].item() == pytest.approx(whole)
    assert correlation_matrix(1e-3 * pattern, eps=2e-3)[0, 1].item() == 0.0


def test_the_pairwise_penalty_is_the_mean_square_excess_over_the_threshold() -> None:
    """Pairs within the threshold are free, opposite streams cost as much as equal ones."""
    bits = torch.tensor([[0.0, 1.0, 0.0, 1.0], [1.0, 0.0, 1.0, 0.0], [0.0, 0.0, 1.0, 1.0]])

    assert pairwise_correlation_penalty(bits[1:], threshold=0.0).item() == 0.0
    assert pairwise_correlation_penalty(bits[:2], threshold=0.2).item() == pytest.approx(0.64)
    assert pairwise_correlation_penalty(bits, threshold=0.2, weight=3.0).item() == pytest.approx(
        3.0 * 0.64 / 3
    )
    assert pairwise_correlation_penalty(bits, threshold=1.0).item() == 0.0


def test_both_penalties_have_the_exact_gradient() -> None:
    """The gradients to streams and correlations agree with finite differences."""
    streams = torch.rand(3, 9, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    observed = torch.tensor([0.1, 0.5, -0.2], dtype=torch.float64)

    assert torch.autograd.gradcheck(
        lambda s: pairwise_correlation_penalty(s, threshold=0.05, weight=2.0),
        (streams.requires_grad_(),),
    )
    assert torch.autograd.gradcheck(
        lambda c: correlation_penalty(c, target=0.25, weight=2.0), (observed.requires_grad_(),)
    )


def test_the_target_penalty_is_the_weighted_mean_square_distance() -> None:
    """The value follows from the distances 0.1, 0.5 and 0.2 to zero."""
    observed = torch.tensor([0.1, 0.5, -0.2])

    assert correlation_penalty(observed, target=0.0, weight=2.0).item() == pytest.approx(0.2)
    assert correlation_penalty(observed, target=0.5).item() == pytest.approx(0.65 / 3)


@pytest.mark.parametrize(
    ("streams", "match"),
    [
        (torch.ones(4), "2D tensor"),
        (torch.ones(1, 4), "at least two streams"),
        (torch.ones(2, 1), "bitstream_length must be at least two"),
        (torch.tensor([[0.0, 1.0], [math.nan, 1.0]]), "only finite values"),
        (torch.tensor([[0.0, 1.0], [math.inf, 1.0]]), "only finite values"),
    ],
)
def test_streams_without_a_correlation_are_refused(streams: torch.Tensor, match: str) -> None:
    """The matrix and the penalty refuse the same streams."""
    with pytest.raises(ValueError, match=match):
        correlation_matrix(streams)
    with pytest.raises(ValueError, match=match):
        pairwise_correlation_penalty(streams, threshold=0.1)


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf])
def test_parameters_out_of_their_domain_are_refused(bad: float) -> None:
    """A NaN is refused like any other value that would make the loss meaningless."""
    streams, observed = torch.eye(2), torch.ones(2)

    calls: tuple[tuple[Callable[[], torch.Tensor], str], ...] = (
        (lambda: correlation_matrix(streams, eps=bad), "eps must be positive and finite"),
        (lambda: pairwise_correlation_penalty(streams, threshold=0.1, eps=bad), "eps must"),
        (lambda: pairwise_correlation_penalty(streams, threshold=bad), "threshold must"),
        (lambda: pairwise_correlation_penalty(streams, threshold=0.1, weight=bad), "weight must"),
        (lambda: correlation_penalty(observed, target=0.0, weight=bad), "weight must"),
        (lambda: correlation_penalty(observed, target=2.0 * bad), "target must"),
    )

    for call, match in calls:
        with pytest.raises(ValueError, match=match):
            call()


@pytest.mark.parametrize(
    ("observed", "match"),
    [
        (torch.empty(0), "observed must not be empty"),
        (torch.tensor([0.1, math.nan]), "observed must contain only finite values"),
    ],
)
def test_correlations_without_a_distance_are_refused(observed: torch.Tensor, match: str) -> None:
    """An empty or undefined observation has no penalty."""
    with pytest.raises(ValueError, match=match):
        correlation_penalty(observed, target=0.0)
