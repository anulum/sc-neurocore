# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for differentiable stochastic-computing estimators

"""Tests for differentiable stochastic-computing training estimators.

The streams themselves are tested in ``test_sc_streams.py``.
"""

from __future__ import annotations

from typing import Any, cast

import pytest

pytest.importorskip("torch")

import torch

from hypothesis import given
from hypothesis import strategies as st

import sc_neurocore.training as training
from sc_neurocore.training.sc_estimators import (
    DifferentiableSCConfig,
    estimate_bitstream_statistics,
    finite_difference_gradients,
    relaxed_sc_multiply,
    sample_sc_bitstreams,
    sampled_sc_multiply,
)

RATE = st.floats(0.0, 1.0)
CORRELATION = st.floats(-1.0, 1.0)


def _config(**overrides: Any) -> DifferentiableSCConfig:
    """Return a bipolar Sobol configuration with some fields replaced."""
    values: dict[str, Any] = {
        "bitstream_length": 256,
        "encoding": "bipolar",
        "generator": "sobol",
        "estimator": "pathwise_relaxation",
        "input_seed": 17,
        "weight_seed": 29,
        "correlation": 0.0,
    }
    return DifferentiableSCConfig(**{**values, **overrides})


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"bitstream_length": 0}, "bitstream_length"),
        ({"bitstream_length": 64.0}, "bitstream_length"),
        ({"encoding": "ternary"}, "encoding"),
        ({"generator": "xoroshiro"}, "generator"),
        ({"estimator": "unknown"}, "estimator"),
        ({"correlation": 1.5}, "correlation"),
        ({"correlation": float("nan")}, "correlation"),
        ({"input_seed": 19, "weight_seed": 19}, "must not reuse the same seed"),
        ({"generator": "lfsr"}, "lfsr_polynomial must be one of"),
        ({"generator": "lfsr", "lfsr_polynomial": "x^16+1"}, "lfsr_polynomial must be one of"),
        ({"lfsr_polynomial": "x^16+x^14+x^13+x^11+1"}, "only supported with generator='lfsr'"),
    ],
)
def test_config_rejects_invalid_contract_values(fields: dict[str, Any], match: str) -> None:
    """A field outside its contract is refused by name."""
    with pytest.raises(ValueError, match=match):
        _config(**fields)


def test_relaxed_bipolar_multiply_matches_independent_product_and_autograd() -> None:
    """Without correlation the value is the product and each gradient the other operand."""
    x = torch.tensor([0.25, -0.5, 0.75], requires_grad=True)
    w = torch.tensor([-0.4, 0.2, 0.5], requires_grad=True)

    result = relaxed_sc_multiply(x, w, _config())
    slope_x, slope_w = torch.autograd.grad(result.value.sum(), (x, w))

    assert torch.allclose(result.value, x * w)
    assert torch.allclose(slope_x, w)
    assert torch.allclose(slope_w, x)
    assert result.length_cost == 1.0 / 256.0
    assert (result.encoding, result.generator, result.estimator) == (
        "bipolar",
        "sobol",
        "pathwise_relaxation",
    )


@pytest.mark.parametrize("correlation", [0.4, -0.4])
def test_relaxed_unipolar_multiply_adds_the_covariance_of_the_streams(correlation: float) -> None:
    """Both streams are one together more or less often by their covariance."""
    x = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    w = torch.tensor([0.4, 0.5, 0.6], dtype=torch.float64)

    value = relaxed_sc_multiply(x, w, _config(encoding="unipolar", correlation=correlation)).value

    covariance = correlation * (x * (1 - x) * w * (1 - w)).sqrt()
    assert torch.allclose(value, x * w + covariance)


@given(first=RATE, second=RATE, correlation=CORRELATION)
def test_the_joint_rate_stays_between_the_limits_of_two_streams(
    first: float, second: float, correlation: float
) -> None:
    """No correlation makes two streams meet more often than the rarer one fires."""
    x, w = (torch.tensor([rate], dtype=torch.float64) for rate in (first, second))

    value = relaxed_sc_multiply(x, w, _config(encoding="unipolar", correlation=correlation)).value

    assert max(0.0, first + second - 1.0) - 1e-12 <= value.item() <= min(first, second) + 1e-12


@given(first=RATE, second=RATE, lower=CORRELATION, higher=CORRELATION)
def test_the_joint_rate_grows_with_the_correlation(
    first: float, second: float, lower: float, higher: float
) -> None:
    """A larger correlation never gives a smaller joint rate."""
    x, w = (torch.tensor([rate], dtype=torch.float64) for rate in (first, second))
    low, high = (
        relaxed_sc_multiply(x, w, _config(encoding="unipolar", correlation=value)).value.item()
        for value in sorted((lower, higher))
    )

    assert low <= high + 1e-12


def test_a_correlation_out_of_reach_takes_the_limit() -> None:
    """Rates of 0.9 and 0.3 meet at most in 0.3 and at least in 0.2 of the cycles."""
    x, w = torch.tensor([0.9]), torch.tensor([0.3])

    high = relaxed_sc_multiply(x, w, _config(encoding="unipolar", correlation=0.8)).value
    low = relaxed_sc_multiply(x, w, _config(encoding="unipolar", correlation=-0.8)).value

    assert high.item() == pytest.approx(0.3)
    assert low.item() == pytest.approx(0.2)


@pytest.mark.parametrize("edge_is_the_weight", [False, True])
@pytest.mark.parametrize("other", [-0.6, 0.3, 0.8])
@pytest.mark.parametrize(
    ("edge", "correlation", "expected"),
    [(-1.0, 0.3, 1.0), (-1.0, -0.3, -1.0), (1.0, 0.3, -1.0), (1.0, -0.3, 1.0), (-1.0, 0.0, None)],
)
def test_the_gradient_at_the_edge_of_the_range_is_that_of_the_inside(
    edge: float, correlation: float, expected: float | None, other: float, edge_is_the_weight: bool
) -> None:
    """At a rate of zero or one the gradient points where the product goes inside the range."""
    config = _config(correlation=correlation)
    at_edge = torch.tensor([edge], dtype=torch.float64, requires_grad=True)
    fixed = torch.tensor([other], dtype=torch.float64, requires_grad=True)
    inside = torch.tensor([edge * (1.0 - 1e-9)], dtype=torch.float64)

    def product(moving: torch.Tensor) -> torch.Tensor:
        operands = (fixed, moving) if edge_is_the_weight else (moving, fixed)
        return relaxed_sc_multiply(*operands, config).value

    value = product(at_edge)
    slope_edge, slope_fixed = torch.autograd.grad(value.sum(), (at_edge, fixed))
    slope = (product(inside) - value) / (inside - at_edge)

    # Without correlation the product is linear and its slope is the other operand.
    wanted = other if expected is None else expected
    assert value.item() == pytest.approx(edge * other)
    assert slope_edge.item() == pytest.approx(wanted)
    assert slope.item() == pytest.approx(wanted, abs=1e-4)
    assert slope_fixed.item() == pytest.approx(edge)


@pytest.mark.parametrize("encoding", ["unipolar", "bipolar"])
@pytest.mark.parametrize("operand", ["input_value", "weight_value"])
@pytest.mark.parametrize(
    ("bad", "match"),
    [
        (torch.tensor([1.1]), "domain"),
        (torch.tensor([-1.1]), "domain"),
        (torch.tensor([float("nan")]), "finite"),
        (torch.tensor([]), "must not be empty"),
    ],
)
def test_products_reject_operands_outside_the_encoding(
    encoding: str, operand: str, bad: torch.Tensor, match: str
) -> None:
    """Either operand is refused by its name and encoding, relaxed or sampled."""
    values = {"input_value": torch.tensor([0.5]), "weight_value": torch.tensor([0.5]), operand: bad}
    config = _config(encoding=encoding)

    with pytest.raises(ValueError, match=match) as refusal:
        relaxed_sc_multiply(**values, config=config)
    assert f"{encoding} {operand}" in str(refusal.value)
    with pytest.raises(ValueError, match=match):
        sampled_sc_multiply(**values, config=config)


@pytest.mark.parametrize("multiply", [relaxed_sc_multiply, sampled_sc_multiply])
def test_products_reject_shapes_that_do_not_broadcast(multiply: Any) -> None:
    """Two and three values have no common shape."""
    with pytest.raises(ValueError, match="broadcast-compatible"):
        multiply(torch.zeros(2), torch.zeros(3), _config())


def test_relaxed_products_broadcast() -> None:
    """A column and a row give the table of their products."""
    x, w = torch.tensor([[0.5], [-0.25]]), torch.tensor([0.4, -0.8, 1.0])

    assert torch.allclose(relaxed_sc_multiply(x, w, _config()).value, x * w)


def test_sampling_refuses_an_unknown_role() -> None:
    """Only the two operands of a product have a source."""
    with pytest.raises(ValueError, match="role must be 'input' or 'weight'"):
        sample_sc_bitstreams(torch.tensor([0.5]), _config(), role=cast(Any, "bias"))


@pytest.mark.parametrize("correlation", [0.0, 0.2, -0.2])
def test_finite_difference_gradient_matches_autograd_for_relaxed_path(correlation: float) -> None:
    """The differentiable product and its difference quotient agree."""
    config = _config(correlation=correlation)
    x = torch.tensor([0.31], dtype=torch.float64, requires_grad=True)
    w = torch.tensor([-0.42], dtype=torch.float64, requires_grad=True)

    gradients = torch.autograd.grad(relaxed_sc_multiply(x, w, config).value.sum(), (x, w))
    slopes = finite_difference_gradients(0.31, -0.42, config)

    assert [gradient.item() for gradient in gradients] == pytest.approx(slopes, abs=1e-6)


@pytest.mark.parametrize("epsilon", [0.0, -1e-4])
def test_finite_differences_need_an_interval(epsilon: float) -> None:
    """The interval of the difference quotient is positive."""
    with pytest.raises(ValueError, match="epsilon must be positive"):
        finite_difference_gradients(0.1, 0.2, _config(), epsilon=epsilon)


def test_bitstream_statistics_expose_rate_variance_and_correlation() -> None:
    """Equal streams correlate fully, orthogonal ones and a constant one not at all."""
    streams = torch.tensor(
        [[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
    )

    stats = estimate_bitstream_statistics(streams.reshape(2, 2, 4))

    assert stats.rate.tolist() == [[0.5, 0.5], [0.5, 1.0]]
    assert stats.variance.tolist() == [[0.25, 0.25], [0.25, 0.0]]
    expected = torch.eye(4)
    expected[0, 1] = expected[1, 0] = 1.0
    assert torch.allclose(stats.correlation, expected, atol=1e-6)
    assert stats.max_abs_off_diagonal_correlation.item() == pytest.approx(1.0)


def test_one_stream_correlates_with_no_other() -> None:
    """There is no pair to report for a single stream."""
    stats = estimate_bitstream_statistics(torch.tensor([[0.0, 1.0, 1.0]]))

    assert stats.correlation.tolist() == [[1.0]]
    assert stats.max_abs_off_diagonal_correlation.item() == 0.0


@pytest.mark.parametrize(
    ("streams", "eps", "match"),
    [
        (torch.tensor([0.0, 1.0]), 1e-8, "shape"),
        (torch.tensor([[1.0]]), 1e-8, "at least two"),
        (torch.tensor([[0.0, 1.0]]), 0.0, "eps must be positive"),
        (torch.tensor([[0.0, float("inf")]]), 1e-8, "finite"),
    ],
)
def test_bitstream_statistics_reject_what_they_cannot_measure(
    streams: torch.Tensor, eps: float, match: str
) -> None:
    """A stream without cycles to compare or without finite values is refused."""
    with pytest.raises(ValueError, match=match):
        estimate_bitstream_statistics(streams, eps=eps)


def test_sampled_products_report_the_statistics_of_their_streams() -> None:
    """The evidence of a sampled product describes the streams it was decoded from."""
    x, w = torch.tensor([0.25, -0.5, 0.75]), torch.tensor([-0.4, 0.2, 0.5])

    sampled = sampled_sc_multiply(x, w, _config(bitstream_length=1_024))

    for sample, statistics in (
        (sampled.input_sample, sampled.input_statistics),
        (sampled.weight_sample, sampled.weight_statistics),
    ):
        assert torch.allclose(statistics.rate, sample.bits.mean(dim=-1))
        assert torch.allclose(statistics.rate * 2.0 - 1.0, sample.decoded)
    agreement = (sampled.input_sample.bits == sampled.weight_sample.bits).float()
    assert torch.equal(sampled.product_bits, agreement)
    assert torch.allclose(sampled.value, agreement.mean(dim=-1) * 2.0 - 1.0)


def test_training_package_exports_the_estimators() -> None:
    """The package offers the same objects as the module."""
    assert training.sample_sc_bitstreams is sample_sc_bitstreams
    assert training.sampled_sc_multiply is sampled_sc_multiply
    assert training.estimate_bitstream_statistics is estimate_bitstream_statistics
    sampled = sampled_sc_multiply(torch.tensor([0.5]), torch.tensor([0.5]), _config())
    assert isinstance(sampled, training.SampledSCProduct)
    assert isinstance(sampled.input_sample, training.SCBitstreamSample)
    assert isinstance(sampled.input_statistics, training.SCBitstreamStatistics)
