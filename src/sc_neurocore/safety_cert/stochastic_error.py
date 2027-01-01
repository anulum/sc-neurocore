# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic product error budget

"""Account for encoder and bit-level correlation error in unipolar products."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from sc_neurocore.stochastic_doctor.diagnostics import compute_scc


@dataclass(frozen=True, slots=True)
class ProductError:
    """One exact decomposition of observed output density minus the requested product.

    The two marginal biases are relative to the requested operand probabilities.
    Marginal error is the product error implied by the observed marginal
    densities alone. Correlation error is joint density minus that empirical
    product. Logic error is observed output density minus joint density.
    """

    observed: float
    reference: float
    left_bias: float
    right_bias: float
    marginal_error: float
    correlation_error: float
    logic_error: float
    signed_error: float
    scc: float


def measure_stochastic_product(
    left: Sequence[int],
    right: Sequence[int],
    output: Sequence[int],
    *,
    left_probability: float,
    right_probability: float,
) -> ProductError:
    """Decompose the error of one observed unipolar multiplier window.

    Parameters
    ----------
    left : Sequence[int]
        Bits of the first input.
    right : Sequence[int]
        Bits of the second input, aligned with the first.
    output : Sequence[int]
        Bits that the circuit put out for them.
    left_probability : float
        Probability requested for the first input, in [0, 1].
    right_probability : float
        Probability requested for the second input, in [0, 1].

    Returns
    -------
    ProductError
        Signed marginal, correlation and logic contributions. They sum to
        the signed product error. SCC describes the two observed operands.

    Raises
    ------
    ValueError
        If the windows differ in length, are empty, or contain non-binary values,
        or a probability is outside [0, 1].
    """
    length = len(left)
    if length == 0 or len(right) != length or len(output) != length:
        raise ValueError("product streams must have equal nonzero length")
    if not (0 <= left_probability <= 1 and 0 <= right_probability <= 1):
        raise ValueError("operand probabilities must be in [0, 1]")
    if any(bit not in (0, 1) for stream in (left, right, output) for bit in stream):
        raise ValueError("product streams must be binary")
    density_left = sum(left) / length
    density_right = sum(right) / length
    joint_density = sum(a & b for a, b in zip(left, right, strict=True)) / length
    observed = sum(output) / length
    reference = left_probability * right_probability
    empirical_product = density_left * density_right
    return ProductError(
        observed=observed,
        reference=reference,
        left_bias=density_left - left_probability,
        right_bias=density_right - right_probability,
        marginal_error=empirical_product - reference,
        correlation_error=joint_density - empirical_product,
        logic_error=observed - joint_density,
        signed_error=observed - reference,
        scc=compute_scc(left, right),
    )


def seed_mean_interval(
    observations: Sequence[float], *, low: float, high: float, confidence: float
) -> dict[str, float]:
    """Bound a seed-population mean by a two-sided Hoeffding interval.

    Parameters
    ----------
    observations : Sequence[float]
        One workload statistic per independent seed-tuple draw. Cycles
        within a bitstream are never treated as independent observations.
    low : float
        Smallest value that the statistic can have.
    high : float
        Largest value that the statistic can have.
    confidence : float
        Per-interval confidence level for the seed-sampling model.

    Returns
    -------
    dict[str, float]
        Sample mean and interval clipped to the known range.

    Raises
    ------
    ValueError
        For fewer than two observations, any value outside the finite range,
        or a confidence level outside (0, 1).
    """
    if not (
        len(observations) >= 2
        and math.isfinite(low)
        and math.isfinite(high)
        and low < high
        and 0 < confidence < 1
        and all(low <= value <= high for value in observations)
    ):
        raise ValueError("invalid seed observations, statistic range or confidence")
    mean = fmean(observations)
    radius = (high - low) * math.sqrt(math.log(2 / (1 - confidence)) / (2 * len(observations)))
    return {"mean": mean, "lower": max(low, mean - radius), "upper": min(high, mean + radius)}
