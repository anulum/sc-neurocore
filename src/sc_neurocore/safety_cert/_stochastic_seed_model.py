# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Seed schedules and exact stochastic product expectations

"""Schedule native encoder seeds and count the exact idealised phase population."""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction
from functools import cache
from random import Random

import numpy as np
from numpy.typing import NDArray

from sc_neurocore.safety_cert.dense_cosim import ScalarFormat, lfsr_step, probability_threshold

ENCODER_PERIOD = 65535
Q88_SCALE = 256
DEFAULT_SEED_POLICIES = ("separate", "shared")
SEED_POLICIES = (*DEFAULT_SEED_POLICIES, "phase-spaced")

_RATE = ScalarFormat("rate", 16, 8, True)


def _require_full_period(states: Sequence[int], successor: int) -> None:
    """Require an enumerated orbit to be one maximal-length nonzero period.

    Parameters
    ----------
    states : sequence of int
        States visited from the starting state, in order.
    successor : int
        The state that follows the last one.

    Raises
    ------
    ValueError
        The orbit does not close, repeats a state, contains zero or has the wrong length.
    """
    if successor != states[0] or len(set(states)) != ENCODER_PERIOD or 0 in states:
        raise ValueError("encoder model lacks a single full nonzero period")


@cache
def _encoder_cycle() -> tuple[int, ...]:
    """Enumerate the nonzero encoder orbit and require one maximal-length period."""
    states = [0xACE1]
    for _ in range(ENCODER_PERIOD - 1):
        states.append(lfsr_step(states[-1]))
    _require_full_period(states, lfsr_step(states[-1]))
    return tuple(states)


def phase_stride(encoder_count: int) -> int:
    """Return the phase separation between neighbouring declared encoders."""
    stride = ENCODER_PERIOD // encoder_count
    if stride == 0:
        raise ValueError("phase-spaced policy requires at most 65535 encoders")
    return stride


def sample_seeds(rng: Random, input_width: int, output_count: int, policy: str) -> tuple[int, ...]:
    """Draw independent base seeds and apply the declared coupling within each draw."""
    encoder_count = input_width * (1 + output_count)
    if policy == "phase-spaced":
        cycle = _encoder_cycle()
        stride = phase_stride(encoder_count)
        start = rng.randrange(ENCODER_PERIOD)
        return tuple(
            cycle[(start + stride * index) % ENCODER_PERIOD] for index in range(encoder_count)
        )
    sampled = tuple(rng.randint(1, ENCODER_PERIOD) for _ in range(encoder_count))
    if policy == "shared":
        return sampled[:input_width] * (1 + output_count)
    return sampled


def _active_states(word: int) -> int:
    """Count the nonzero states below the native Q8.8 encoder threshold."""
    return max(0, probability_threshold(word, _RATE) - 1)


def _rational(value: Fraction) -> dict[str, int]:
    """Serialise the exact signed ratio without narrowing it to binary floating point."""
    return {"numerator": value.numerator, "denominator": value.denominator}


def _joint_prefix(
    cycle: NDArray[np.int64], lagged: NDArray[np.int64], word: int
) -> NDArray[np.int64]:
    """Count left ranks up to each nonzero state conditional on the right threshold."""
    active = cycle[lagged <= _active_states(word)]
    return np.bincount(active, minlength=ENCODER_PERIOD + 1).cumsum(dtype=np.int64)


def _case_errors(
    values: tuple[int, ...],
    weight: int,
    policy: str,
    prefix: NDArray[np.int64] | None,
) -> tuple[Fraction, ...]:
    """Compute exact mean output minus the ideal Q8.8 product for each input case."""
    right = _active_states(weight)
    errors = []
    for value in values:
        left = _active_states(value)
        if prefix is not None:
            product = Fraction(int(prefix[left]), ENCODER_PERIOD)
        elif policy == "shared":
            product = Fraction(min(left, right), ENCODER_PERIOD)
        else:
            product = Fraction(left * right, ENCODER_PERIOD**2)
        errors.append(product - Fraction(value * weight, Q88_SCALE**2))
    return tuple(errors)


def analytical_error_budget(
    inputs: tuple[tuple[int, ...], ...],
    weights: tuple[tuple[int, ...], ...],
    policy: str,
) -> list[dict[str, object]]:
    """Return per-operation signed expectations under the stated encoder seed population.

    A uniform initial state stays uniform after a fixed number of steps.
    For independent seeds the two counts factor. Coupled seeds have one
    common uniform phase with a fixed lag, so the joint prefix is exact.
    This identity concerns the mean for any window length and says nothing
    about single-window error tails, classification accuracy or routed power.
    """
    orbit = _encoder_cycle()
    width = len(inputs[0])
    columns = tuple(zip(*inputs, strict=True))
    stride = phase_stride(width * (1 + len(weights))) if policy == "phase-spaced" else 0
    cycle = np.asarray(orbit, dtype=np.int64) if stride else None
    records = []
    for output, row in enumerate(weights):
        lag = (output + 1) * width * stride
        prefixes = {}
        if cycle is not None:
            lagged = np.roll(cycle, -lag)
            prefixes = {word: _joint_prefix(cycle, lagged, word) for word in set(row)}
        for column, weight in zip(columns, row, strict=True):
            errors = _case_errors(column, weight, policy, prefixes.get(weight))
            record: dict[str, object] = {
                "mean_signed_error": _rational(sum(errors, Fraction()) / len(errors)),
                "case_signed_errors": [_rational(error) for error in errors],
            }
            if policy != "separate":
                record["relative_phase"] = lag
            records.append(record)
    return records
