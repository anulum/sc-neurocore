# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Differentiable stochastic-computing estimators

"""Differentiable stochastic-computing estimators for SC-aware training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from ._sc_streams import (
    LFSR_TAP_MASKS,
    SCGenerator,
    SCRole,
    lfsr_phases_are_independent,
    paired_seeds,
    sample_pair,
    sample_role,
    start_state,
)
from .sc_correlation_regularizers import pearson_correlation

SCEncoding = Literal["unipolar", "bipolar"]
SCEstimator = Literal["pathwise_relaxation", "straight_through", "score_function"]

SC_ENCODINGS: tuple[SCEncoding, ...] = ("unipolar", "bipolar")
SC_GENERATORS: tuple[SCGenerator, ...] = (
    "bernoulli",
    "sobol",
    "halton",
    "lfsr",
    "low_discrepancy",
)
SC_ESTIMATORS: tuple[SCEstimator, ...] = (
    "pathwise_relaxation",
    "straight_through",
    "score_function",
)
SUPPORTED_LFSR_POLYNOMIALS: tuple[str, ...] = tuple(LFSR_TAP_MASKS)


@dataclass(frozen=True, slots=True)
class DifferentiableSCConfig:
    """Validated contract for differentiable SC training operators.

    Attributes
    ----------
    bitstream_length : int
        Number of cycles of each stream.
    encoding : SCEncoding, default="bipolar"
        One of "unipolar", "bipolar".
        Range of the values: 0 to 1, or -1 to 1.
    generator : SCGenerator, default="sobol"
        One of "bernoulli", "sobol", "halton", "lfsr", "low_discrepancy".
        Source of the streams; ``low_discrepancy`` is another name for ``sobol``.
    estimator : SCEstimator, default="pathwise_relaxation"
        One of "pathwise_relaxation", "straight_through", "score_function".
        Gradient estimator the training step uses.
    input_seed : int, default=1
        Seed of the source of the input.
    weight_seed : int, default=2
        Seed of the source of the weight. Both must start the generator in two states whose streams
        multiply correctly.
    correlation : float, default=0.0
        Pearson correlation asked between the two streams of a product, from -1 to 1.
        Two streams of given rates reach only a part of that range; beyond it the
        product takes the nearest value that two such streams can have.
    lfsr_polynomial : str | None, default=None
        Feedback polynomial of an ``lfsr`` generator, one of
        ``SUPPORTED_LFSR_POLYNOMIALS``.
    """

    bitstream_length: int
    encoding: SCEncoding = "bipolar"
    generator: SCGenerator = "sobol"
    estimator: SCEstimator = "pathwise_relaxation"
    input_seed: int = 1
    weight_seed: int = 2
    correlation: float = 0.0
    lfsr_polynomial: str | None = None

    def __post_init__(self) -> None:
        """Check the fields and the independence of the two sources.

        Raises
        ------
        ValueError
            If a field is outside its contract or the two seeds give dependent streams.
        """
        if not isinstance(self.bitstream_length, int) or self.bitstream_length <= 0:
            raise ValueError("bitstream_length must be a positive integer")
        if self.encoding not in SC_ENCODINGS:
            raise ValueError(f"encoding must be one of {SC_ENCODINGS}")
        if self.generator not in SC_GENERATORS:
            raise ValueError(f"generator must be one of {SC_GENERATORS}")
        if self.estimator not in SC_ESTIMATORS:
            raise ValueError(f"estimator must be one of {SC_ESTIMATORS}")
        if self.input_seed == self.weight_seed:
            raise ValueError("input_seed and weight_seed must not reuse the same seed")
        if not -1.0 <= float(self.correlation) <= 1.0:
            raise ValueError("correlation must be in the closed interval [-1, 1]")
        if self.generator == "lfsr":
            if self.lfsr_polynomial not in SUPPORTED_LFSR_POLYNOMIALS:
                raise ValueError(
                    "lfsr_polynomial must be one of "
                    f"{SUPPORTED_LFSR_POLYNOMIALS} for lfsr generator"
                )
        elif self.lfsr_polynomial is not None:
            raise ValueError("lfsr_polynomial is only supported with generator='lfsr'")
        self._require_separate_sources()

    def _require_separate_sources(self) -> None:
        first, second = (
            start_state(seed, self.generator, self.lfsr_polynomial)
            for seed in (self.input_seed, self.weight_seed)
        )
        if self.generator == "lfsr" and not lfsr_phases_are_independent(
            first, second, str(self.lfsr_polynomial)
        ):
            raise ValueError(
                "input_seed and weight_seed start the register at phases whose streams "
                "depend on each other; choose another weight_seed"
            )
        if self.generator != "halton" and first == second:
            raise ValueError("input_seed and weight_seed start the generator in the same state")


@dataclass(frozen=True, slots=True)
class RelaxedSCProduct:
    """Result bundle for a differentiable relaxed SC product.

    Attributes
    ----------
    value : torch.Tensor
        Expected product, differentiable in both operands.
    bitstream_length : int
        Number of cycles the product stands for.
    encoding : SCEncoding
        One of "unipolar", "bipolar".
        Range of the values.
    generator : SCGenerator
        Source of the streams.
    estimator : SCEstimator
        Gradient estimator the training step uses.
    """

    value: torch.Tensor
    bitstream_length: int
    encoding: SCEncoding
    generator: SCGenerator
    estimator: SCEstimator

    @property
    def length_cost(self) -> float:
        """Return the reciprocal of the bitstream length."""
        return 1.0 / float(self.bitstream_length)


@dataclass(frozen=True, slots=True)
class SCBitstreamSample:
    """Sampled SC bitstreams with decoded values.

    Attributes
    ----------
    bits : torch.Tensor
        Zeros and ones; the last axis runs over the cycles.
    decoded : torch.Tensor
        Value each stream decodes to.
    probabilities : torch.Tensor
        Probability of a one each stream was sampled with.
    bitstream_length : int
        Number of cycles.
    encoding : SCEncoding
        One of "unipolar", "bipolar".
        Range of the values.
    generator : SCGenerator
        Source of the streams.
    role : SCRole
        One of "input", "weight".
        Operand the streams stand for.
    """

    bits: torch.Tensor
    decoded: torch.Tensor
    probabilities: torch.Tensor
    bitstream_length: int
    encoding: SCEncoding
    generator: SCGenerator
    role: SCRole


@dataclass(frozen=True, slots=True)
class SCBitstreamStatistics:
    """Rate, variance, and correlation evidence for sampled bitstreams.

    Attributes
    ----------
    rate : torch.Tensor
        Mean of each stream.
    variance : torch.Tensor
        Variance of each stream.
    correlation : torch.Tensor
        Pearson correlation of every pair of streams.
    max_abs_off_diagonal_correlation : torch.Tensor
        Largest magnitude among the pairs of two different streams.
    """

    rate: torch.Tensor
    variance: torch.Tensor
    correlation: torch.Tensor
    max_abs_off_diagonal_correlation: torch.Tensor


@dataclass(frozen=True, slots=True)
class SampledSCProduct:
    """Decoded sampled SC multiply result and stream statistics.

    Attributes
    ----------
    value : torch.Tensor
        Product decoded from the streams.
    input_sample : SCBitstreamSample
        Streams of the input, one for each product, in the shape of the product.
    weight_sample : SCBitstreamSample
        Streams of the weight, one for each product, in the shape of the product.
    product_bits : torch.Tensor
        Streams of the product.
    input_statistics : SCBitstreamStatistics
        Evidence about the streams of the input.
    weight_statistics : SCBitstreamStatistics
        Evidence about the streams of the weight.
    """

    value: torch.Tensor
    input_sample: SCBitstreamSample
    weight_sample: SCBitstreamSample
    product_bits: torch.Tensor
    input_statistics: SCBitstreamStatistics
    weight_statistics: SCBitstreamStatistics


def _require_domain(name: str, value: torch.Tensor, lower: float, upper: float) -> None:
    if value.numel() == 0:
        raise ValueError(f"{name} must not be empty")
    detached = value.detach()
    if not bool(torch.isfinite(detached).all()):
        raise ValueError(f"{name} must contain only finite values")
    if bool((detached < lower).any() or (detached > upper).any()):
        raise ValueError(f"{name} must be in the {lower:g}..{upper:g} {name} domain")


def bernoulli_product_expectation(
    input_probability: torch.Tensor,
    weight_probability: torch.Tensor,
    correlation: torch.Tensor | float,
) -> torch.Tensor:
    """Return the probability that two correlated Bernoulli streams are both one.

    Two streams with rates ``p`` and ``q`` are both one with a probability between
    ``max(0, p + q - 1)`` and ``min(p, q)``. A correlation that asks for more takes the
    limit, and there the gradient is that of the limit.

    Parameters
    ----------
    input_probability : torch.Tensor
        Rate of the stream of the input, from 0 to 1.
    weight_probability : torch.Tensor
        Rate of the stream of the weight, from 0 to 1, broadcast with the input.
    correlation : torch.Tensor | float
        Pearson correlation of the two streams, one number from -1 to 1.

    Returns
    -------
    torch.Tensor
        Joint probability, differentiable in the rates and in a tensor ``correlation``.
    """
    independent = input_probability * weight_probability
    if isinstance(correlation, float) and correlation == 0.0:
        return independent
    variance = independent * (1.0 - input_probability) * (1.0 - weight_probability)
    spread = torch.sqrt(torch.clamp(variance, min=torch.finfo(independent.dtype).tiny))
    expected = independent + correlation * spread
    rarer = torch.minimum(input_probability, weight_probability)
    commoner = torch.maximum(input_probability, weight_probability)
    sign = correlation.item() if isinstance(correlation, torch.Tensor) else correlation
    if sign > 0.0:
        return torch.where(expected < rarer, expected, rarer)
    if sign < 0.0:
        # In this order the limit is exact at a rate of one, where the sum p + q - 1 can
        # round below the product and hide that the limit is reached.
        lower = torch.clamp(rarer - (1.0 - commoner), min=0.0)
        return torch.where(expected > lower, expected, lower)
    return expected


def expected_sc_product(
    input_value: torch.Tensor,
    weight_value: torch.Tensor,
    encoding: SCEncoding,
    correlation: torch.Tensor | float,
) -> torch.Tensor:
    """Return the expected value of a stochastic-computing multiplier.

    An AND gate multiplies two unipolar streams and an XNOR gate two bipolar ones.

    Parameters
    ----------
    input_value : torch.Tensor
        Input in the range of the encoding.
    weight_value : torch.Tensor
        Weight in the range of the encoding, broadcast with the input.
    encoding : SCEncoding
        One of "unipolar", "bipolar".
        Range of the values.
    correlation : torch.Tensor | float
        Pearson correlation of the two streams, one number from -1 to 1.

    Returns
    -------
    torch.Tensor
        Expected product, differentiable in the operands and in a tensor
        ``correlation``.

    Notes
    -----
    A called function raises ``ValueError`` if an operand is empty, holds a value that is not
    finite, or leaves the range.
    """
    lower = 0.0 if encoding == "unipolar" else -1.0
    _require_domain(f"{encoding} input_value", input_value, lower, 1.0)
    _require_domain(f"{encoding} weight_value", weight_value, lower, 1.0)
    if encoding == "unipolar":
        return bernoulli_product_expectation(input_value, weight_value, correlation)
    p_input = (input_value + 1.0) * 0.5
    p_weight = (weight_value + 1.0) * 0.5
    both = bernoulli_product_expectation(p_input, p_weight, correlation)
    return 4.0 * both - 2.0 * p_input - 2.0 * p_weight + 1.0


def _probabilities_from_values(
    values: torch.Tensor,
    config: DifferentiableSCConfig,
) -> torch.Tensor:
    if config.encoding == "unipolar":
        _require_domain("unipolar values", values, 0.0, 1.0)
        return values
    _require_domain("bipolar values", values, -1.0, 1.0)
    return (values + 1.0) * 0.5


def _decode_probabilities(
    probabilities: torch.Tensor, config: DifferentiableSCConfig
) -> torch.Tensor:
    if config.encoding == "unipolar":
        return probabilities
    return probabilities * 2.0 - 1.0


def _bitstream_sample(
    rows: list[torch.Tensor],
    probabilities: torch.Tensor,
    config: DifferentiableSCConfig,
    role: SCRole,
) -> SCBitstreamSample:
    bits = torch.stack(rows).reshape(*probabilities.shape, config.bitstream_length)
    bits = bits.to(device=probabilities.device)
    return SCBitstreamSample(
        bits=bits,
        decoded=_decode_probabilities(bits.mean(dim=-1), config),
        probabilities=probabilities,
        bitstream_length=config.bitstream_length,
        encoding=config.encoding,
        generator=config.generator,
        role=role,
    )


def sample_sc_bitstreams(
    values: torch.Tensor,
    config: DifferentiableSCConfig,
    *,
    role: SCRole,
) -> SCBitstreamSample:
    """Sample one deterministic bitstream for each value of one operand.

    Parameters
    ----------
    values : torch.Tensor
        Values in the range of ``config.encoding``.
    config : DifferentiableSCConfig
        Length, encoding, generator and seeds of the streams.
    role : SCRole
        One of "input", "weight".
        Operand the values stand for; it selects the seed and the source.

    Returns
    -------
    SCBitstreamSample
        Streams in the shape of ``values`` with one more axis for the cycles.

    Raises
    ------
    ValueError
        If ``role`` is unknown or a value leaves the range.
    """
    if role not in ("input", "weight"):
        raise ValueError("role must be 'input' or 'weight'")
    probabilities = _probabilities_from_values(values, config)
    flat = probabilities.detach().reshape(-1).tolist()
    seeds = paired_seeds(
        config.input_seed, config.weight_seed, config.generator, config.lfsr_polynomial, len(flat)
    )
    rows = [
        sample_role(
            probability,
            config.bitstream_length,
            pair[0] if role == "input" else pair[1],
            config.generator,
            config.lfsr_polynomial,
            role,
        )
        for probability, pair in zip(flat, seeds, strict=True)
    ]
    return _bitstream_sample(rows, probabilities, config, role)


def estimate_bitstream_statistics(
    streams: torch.Tensor, *, eps: float = 1e-8
) -> SCBitstreamStatistics:
    """Return rate, variance, and Pearson correlation evidence for bitstreams.

    Parameters
    ----------
    streams : torch.Tensor
        Finite streams; the last axis runs over at least two cycles.
    eps : float, default=1e-08
        Largest norm of the centred stream that still counts as constant. A constant
        stream correlates with no other stream.

    Returns
    -------
    SCBitstreamStatistics
        Rate and variance of each stream and the correlation of every pair.

    Raises
    ------
    ValueError
        If the shape, ``eps`` or a value of ``streams`` is out of its domain.
    """
    if streams.ndim < 2:
        raise ValueError("streams must have shape (..., bitstream_length)")
    if streams.shape[-1] < 2:
        raise ValueError("bitstream_length must be at least two")
    if not bool(torch.isfinite(streams.detach()).all()):
        raise ValueError("streams must contain only finite values")

    flat = streams.reshape(-1, streams.shape[-1]).to(dtype=torch.float32)
    rate = flat.mean(dim=-1).reshape(streams.shape[:-1])
    variance = flat.var(dim=-1, unbiased=False).reshape(streams.shape[:-1])

    correlation = pearson_correlation(flat, eps)
    if correlation.shape[0] <= 1:
        max_off_diagonal = torch.zeros((), dtype=correlation.dtype, device=correlation.device)
    else:
        mask = ~torch.eye(correlation.shape[0], dtype=torch.bool, device=correlation.device)
        max_off_diagonal = correlation[mask].abs().max()

    return SCBitstreamStatistics(
        rate=rate,
        variance=variance,
        correlation=correlation,
        max_abs_off_diagonal_correlation=max_off_diagonal,
    )


def _require_broadcastable(input_value: torch.Tensor, weight_value: torch.Tensor) -> None:
    try:
        torch.broadcast_shapes(input_value.shape, weight_value.shape)
    except RuntimeError as exc:
        raise ValueError("input_value and weight_value must be broadcast-compatible") from exc


def relaxed_sc_multiply(
    input_value: torch.Tensor,
    weight_value: torch.Tensor,
    config: DifferentiableSCConfig,
) -> RelaxedSCProduct:
    """Return differentiable expected SC multiplication under the config contract.

    Parameters
    ----------
    input_value : torch.Tensor
        Input in the range of ``config.encoding``.
    weight_value : torch.Tensor
        Weight in the range of ``config.encoding``, broadcast with the input.
    config : DifferentiableSCConfig
        Encoding and correlation of the streams.

    Returns
    -------
    RelaxedSCProduct
        Expected product with the settings it was computed under.

    Notes
    -----
    A called function raises ``ValueError`` if the shapes do not broadcast or an operand leaves its
    range.
    """
    _require_broadcastable(input_value, weight_value)
    return RelaxedSCProduct(
        value=expected_sc_product(
            input_value, weight_value, config.encoding, float(config.correlation)
        ),
        bitstream_length=config.bitstream_length,
        encoding=config.encoding,
        generator=config.generator,
        estimator=config.estimator,
    )


def sampled_sc_multiply(
    input_value: torch.Tensor,
    weight_value: torch.Tensor,
    config: DifferentiableSCConfig,
) -> SampledSCProduct:
    """Sample SC bitstreams, multiply them, and decode the empirical product.

    Each product has a pair of streams of its own. The two streams of a pair have the
    correlation the config asks for, or the nearest one their rates allow, so the
    sampled value approaches :func:`relaxed_sc_multiply` as the streams get longer.

    Parameters
    ----------
    input_value : torch.Tensor
        Input in the range of ``config.encoding``.
    weight_value : torch.Tensor
        Weight in the range of ``config.encoding``, broadcast with the input.
    config : DifferentiableSCConfig
        Length, encoding, generator, seeds and correlation of the streams.

    Returns
    -------
    SampledSCProduct
        Decoded product, the streams of both operands and evidence about them.

    Notes
    -----
    A called function raises ``ValueError`` if the shapes do not broadcast, an operand leaves its
    range, or the streams have fewer than two cycles.
    """
    _require_broadcastable(input_value, weight_value)
    input_probabilities, weight_probabilities = torch.broadcast_tensors(
        _probabilities_from_values(input_value, config),
        _probabilities_from_values(weight_value, config),
    )
    flat_input = input_probabilities.detach().reshape(-1).to(torch.float64)
    flat_weight = weight_probabilities.detach().reshape(-1).to(torch.float64)
    both = bernoulli_product_expectation(flat_input, flat_weight, float(config.correlation))
    seeds = paired_seeds(
        config.input_seed,
        config.weight_seed,
        config.generator,
        config.lfsr_polynomial,
        flat_input.numel(),
    )
    rows = [
        sample_pair(
            p_input,
            p_weight,
            p_both,
            config.bitstream_length,
            pair,
            config.generator,
            config.lfsr_polynomial,
        )
        for p_input, p_weight, p_both, pair in zip(
            flat_input.tolist(), flat_weight.tolist(), both.tolist(), seeds, strict=True
        )
    ]
    input_sample = _bitstream_sample([row[0] for row in rows], input_probabilities, config, "input")
    weight_sample = _bitstream_sample(
        [row[1] for row in rows], weight_probabilities, config, "weight"
    )
    if config.encoding == "unipolar":
        product_bits = input_sample.bits * weight_sample.bits
    else:
        product_bits = (input_sample.bits == weight_sample.bits).to(dtype=torch.float32)
    return SampledSCProduct(
        value=_decode_probabilities(product_bits.mean(dim=-1), config),
        input_sample=input_sample,
        weight_sample=weight_sample,
        product_bits=product_bits,
        input_statistics=estimate_bitstream_statistics(input_sample.bits),
        weight_statistics=estimate_bitstream_statistics(weight_sample.bits),
    )


def finite_difference_gradients(
    input_value: float,
    weight_value: float,
    config: DifferentiableSCConfig,
    *,
    epsilon: float = 1e-4,
) -> tuple[float, float]:
    """Central finite-difference gradients for deterministic relaxed SC operators.

    Parameters
    ----------
    input_value : float
        Input, which stays in its range when ``epsilon`` is added or taken away.
    weight_value : float
        Weight, which stays in its range when ``epsilon`` is added or taken away.
    config : DifferentiableSCConfig
        Encoding and correlation of the streams.
    epsilon : float, default=0.0001
        Half of the interval the difference is taken over.

    Returns
    -------
    tuple[float, float]
        Gradient in the input and gradient in the weight.

    Raises
    ------
    ValueError
        If ``epsilon`` is not positive or an operand leaves its range.
    """
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive")

    def evaluate(x_value: float, w_value: float) -> float:
        x = torch.tensor([x_value], dtype=torch.float64)
        w = torch.tensor([w_value], dtype=torch.float64)
        return float(relaxed_sc_multiply(x, w, config).value.sum().item())

    grad_input = (
        evaluate(input_value + epsilon, weight_value)
        - evaluate(input_value - epsilon, weight_value)
    ) / (2.0 * epsilon)
    grad_weight = (
        evaluate(input_value, weight_value + epsilon)
        - evaluate(input_value, weight_value - epsilon)
    ) / (2.0 * epsilon)
    return grad_input, grad_weight
