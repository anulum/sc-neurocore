# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Classification evidence from stochastic output scores

"""Score one labelled workload and evaluate a seed-mean accuracy requirement."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from sc_neurocore.safety_cert.stochastic_error import seed_mean_interval

AccuracyVerdict = Literal["pass", "violation", "undetermined"]


@dataclass(frozen=True, slots=True)
class Classification:
    """Integer output scores, selected classes, zero-based tie cases and accuracy."""

    scores: tuple[tuple[int, ...], ...]
    predictions: tuple[int, ...]
    tied_cases: tuple[int, ...]
    accuracy: float


def classify_scores(scores: tuple[tuple[int, ...], ...], labels: tuple[int, ...]) -> Classification:
    """Select the lowest index among tied maximum scores and compare with labels."""
    maxima = tuple(max(row) for row in scores)
    predictions = tuple(row.index(maximum) for row, maximum in zip(scores, maxima, strict=True))
    tied = tuple(
        index
        for index, (row, maximum) in enumerate(zip(scores, maxima, strict=True))
        if row.count(maximum) > 1
    )
    correct = sum(
        prediction == label for prediction, label in zip(predictions, labels, strict=True)
    )
    return Classification(scores, predictions, tied, correct / len(labels))


def fixed_point_scores(
    inputs: tuple[tuple[int, ...], ...], weights: tuple[tuple[int, ...], ...]
) -> tuple[tuple[int, ...], ...]:
    """Compute exact integer dot products before stochastic encoding."""
    return tuple(
        tuple(sum(x * w for x, w in zip(vector, row, strict=True)) for row in weights)
        for vector in inputs
    )


def fixed_point_classification(
    inputs: tuple[tuple[int, ...], ...],
    weights: tuple[tuple[int, ...], ...],
    labels: tuple[int, ...],
) -> Classification:
    """Evaluate class scores against labels before stochastic encoding."""
    return classify_scores(fixed_point_scores(inputs, weights), labels)


def accuracy_interval(trials: Sequence[Classification], confidence: float) -> dict[str, float]:
    """Estimate accuracy over seed draws for the fixed labelled workload."""
    return seed_mean_interval(
        [trial.accuracy for trial in trials], low=0, high=1, confidence=confidence
    )


def check_accuracy(interval: dict[str, float], minimum: float) -> AccuracyVerdict:
    """Pass on a qualifying lower bound and reject on a disqualifying upper bound."""
    if interval["lower"] >= minimum:
        return "pass"
    if interval["upper"] < minimum:
        return "violation"
    return "undetermined"
