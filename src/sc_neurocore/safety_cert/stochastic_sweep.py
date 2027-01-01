# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic dot-product design-space sweep

"""Measure a fixed unipolar workload on compiled SC hardware across seed and length choices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from random import Random
from statistics import fmean
from typing import Any

from sc_neurocore.safety_cert._dot_measurement_harness import qualify_measurement_harness
from sc_neurocore.safety_cert._fixed_point_sweep_baseline import observe_fixed_point_baseline
from sc_neurocore.safety_cert._stochastic_classification import (
    accuracy_interval,
    check_accuracy,
    fixed_point_classification,
)
from sc_neurocore.safety_cert._stochastic_seed_model import (
    ENCODER_PERIOD,
    analytical_error_budget,
    phase_stride,
    sample_seeds,
)
from sc_neurocore.safety_cert._stochastic_sweep_trial import (
    DotProductWorkload,
    SweepConfig,
    _observe_trial,
    _Trial,
)
from sc_neurocore.safety_cert.stochastic_error import seed_mean_interval

__all__ = ["DotProductWorkload", "SweepConfig", "sweep_stochastic_dot_product"]

_SCOPE = "mean over uniform base-seed draws with the declared policy, workload and length"


def _unipolar_interval(values: Sequence[float], confidence: float) -> dict[str, float]:
    """Bound a mean absolute statistic in probability units."""
    return seed_mean_interval(values, low=0, high=1, confidence=confidence)


def _op_statistics(
    trials: Sequence[_Trial], confidence: float
) -> tuple[list[dict[str, Any]], float]:
    """Aggregate per-term error with case-wise encoder bias to avoid cancellation."""
    count = len(trials[0].term_errors[0])
    worst_bias = 0.0
    operations = []
    for index in range(count):
        signed = [fmean(row[index].signed_error for row in trial.term_errors) for trial in trials]
        absolute = [
            fmean(abs(row[index].signed_error) for row in trial.term_errors) for trial in trials
        ]
        marginal = []
        for case in range(len(trials[0].term_errors)):
            samples = [trial.term_errors[case][index] for trial in trials]
            left = seed_mean_interval(
                [term.left_bias for term in samples], low=-1, high=1, confidence=confidence
            )
            right = seed_mean_interval(
                [term.right_bias for term in samples], low=-1, high=1, confidence=confidence
            )
            worst_bias = max(worst_bias, abs(left["mean"]), abs(right["mean"]))
            marginal.append({"left_bias": left, "right_bias": right})
        operations.append(
            {
                "term": index,
                "signed_error": seed_mean_interval(signed, low=-1, high=1, confidence=confidence),
                "absolute_error": _unipolar_interval(absolute, confidence),
                "case_encoder_bias": marginal,
                "mean_abs_scc": fmean(
                    abs(row[index].scc) for trial in trials for row in trial.term_errors
                ),
            }
        )
    return operations, worst_bias


def _attach_seed_evidence(
    guarantees: dict[str, Any],
    operations: Sequence[dict[str, Any]],
    analytic: Sequence[dict[str, object]],
    config: SweepConfig,
) -> None:
    """Attach the sampled budget and exact expectation to each AND gate's probabilistic guarantee.

    An AND gate carries exactly one guarantee, the PROBABILISTIC one: the summary's rule for
    ``sc.and`` names no library module.

    Parameters
    ----------
    guarantees : dict[str, Any]
        Guarantee summary of the representative graph; its AND entries are annotated in place.
    operations : Sequence[dict[str, Any]]
        Per-term sampled error budgets, in AND order; each gains its exact expectation.
    analytic : Sequence[dict[str, object]]
        Per-term exact signed expectations under the seed policy, in AND order.
    config : SweepConfig
        Confidence and trial count the budgets were sampled with.

    Raises
    ------
    ValueError
        The summary, budgets and expectations name different numbers of AND gates.
    """
    for entry, budget, expectation in zip(
        (entry for entry in guarantees["operations"] if entry["operation"] == "sc.and"),
        operations,
        analytic,
        strict=True,
    ):
        for evidence in entry["guarantees"]:
            evidence["empirical_error"] = {
                "scope": _SCOPE,
                "confidence": config.confidence,
                "seed_trials": config.trials,
                **budget,
            }
            evidence["analytical_seed_expectation"] = {
                "scope": "signed mean under the declared encoder recurrence and seed policy",
                **expectation,
            }
        budget["analytical_seed_expectation"] = expectation


def _point(
    workload: DotProductWorkload,
    config: SweepConfig,
    length: int,
    policy: str,
    analytic: list[dict[str, object]],
) -> dict[str, Any]:
    """Evaluate one window length and seed-sharing policy against the acceptance budget."""
    rng = Random(config.seed)
    width = len(workload.inputs[0])
    trials = []
    route = None
    guarantees = None
    for index in range(config.trials):
        seeds = sample_seeds(rng, width, len(workload.weights), policy)
        trial, result, summary = _observe_trial(workload, config, length, seeds, route=index == 0)
        trials.append(trial)
        if result is not None:
            route, guarantees = result, summary
    assert route is not None and guarantees is not None
    operations, worst_bias = _op_statistics(trials, config.confidence)
    absolute = [fmean(abs(error) for row in trial.dot_errors for error in row) for trial in trials]
    _attach_seed_evidence(guarantees, operations, analytic, config)
    bias_pass = worst_bias <= config.max_encoder_bias
    power_mw = fmean(trial.estimated_dynamic_mw for trial in trials)
    verdict = route["verdict"] if bias_pass else "violation"
    classification: dict[str, Any] = {}
    if workload.labels is not None:
        interval = accuracy_interval(
            [trial.classification for trial in trials if trial.classification is not None],
            config.confidence,
        )
        classification["accuracy"] = interval
        if config.minimum_accuracy is not None:
            accuracy_verdict = check_accuracy(interval, config.minimum_accuracy)
            classification["requirement"] = {
                "minimum": config.minimum_accuracy,
                "verdict": accuracy_verdict,
            }
            if accuracy_verdict == "violation" or verdict == "pass":
                verdict = accuracy_verdict
    return {
        "length": length,
        "seed_policy": policy,
        "absolute_dot_error": _unipolar_interval(absolute, config.confidence),
        "max_observed_encoder_bias": worst_bias,
        "encoder_bias_pass": bias_pass,
        "operation_error_budgets": operations,
        "modeled_dynamic_mw": power_mw,
        "modeled_window_energy_nj": power_mw * length / config.clock_mhz,
        "window_cycles": length,
        "post_reset_latency_cycles": 2 * length,
        "representative_route": route,
        "representative_guarantees": guarantees,
        "verdict": verdict,
        **({"classification": classification} if classification else {}),
        "seed_trials": [
            {name: value for name, value in asdict(trial).items() if value is not None}
            for trial in trials
        ],
    }


def _frontier(points: Sequence[dict[str, Any]]) -> list[int]:
    """Return indices of feasible points undominated in error, cycles and modelled energy."""
    objectives = {
        index: (
            point["absolute_dot_error"]["upper"],
            point["post_reset_latency_cycles"],
            point["modeled_window_energy_nj"],
            1 - point["classification"]["accuracy"]["lower"] if "classification" in point else 0,
        )
        for index, point in enumerate(points)
        if point["verdict"] == "pass"
    }
    return [
        index
        for index, values in objectives.items()
        if not any(
            other != values and all(a <= b for a, b in zip(other, values, strict=True))
            for other in objectives.values()
        )
    ]


def sweep_stochastic_dot_product(
    workload: DotProductWorkload, config: SweepConfig
) -> dict[str, Any]:
    """Run the native-emitter, Icarus and FPGA routing sweep.

    Parameters
    ----------
    workload : DotProductWorkload
        Fixed unipolar matrices measured under every design configuration.
    config : SweepConfig
        Requested bitstream lengths, seed population, bias and target settings.

    Returns
    -------
    dict[str, Any]
        Trial identities and measurements, per-operator error estimates and
        intervals, representative route records and feasible Pareto indices.
        Labelled workloads include per-trial classifications and a fixed-point baseline.
        A minimum accuracy gate uses the interval for seed-mean accuracy on the workload.
        Dynamic power and energy are model estimates based on simulated VCD.
        Latency counts the two windows needed for a fully post-reset hardware popcount.

    Raises
    ------
    ValueError
        The native compiler or reference rejects the graph, or an accuracy gate lacks labels.
    CosimError
        The simulator fails or its observed trace disagrees with the reference.
    SimulatorUnavailableError
        Icarus is unavailable.
    """
    if config.minimum_accuracy is not None and workload.labels is None:
        raise ValueError("minimum accuracy requires workload labels")
    reported_workload = asdict(workload)
    reported_config = asdict(config)
    classification: dict[str, Any] = {}
    if workload.labels is None:
        del reported_workload["labels"]
    else:
        classification = {
            "scope": "mean classification accuracy over sampled seed tuples on the declared labelled workload",
            "tie_break": "lowest output index among maximal integer scores",
            "trial_scores": "sums of RTL committed product counts by output",
            "baseline": asdict(
                fixed_point_classification(workload.inputs, workload.weights, workload.labels)
            ),
        }
    if config.minimum_accuracy is None:
        del reported_config["minimum_accuracy"]
    if not config.binary_baseline:
        del reported_config["binary_baseline"]
    if not config.measurement_harness:
        del reported_config["measurement_harness"]
    policies = config.seed_policies
    expectations = {
        policy: analytical_error_budget(workload.inputs, workload.weights, policy)
        for policy in policies
    }
    encoder_count = len(workload.inputs[0]) * (1 + len(workload.weights))
    points = [
        _point(workload, config, length, policy, expectations[policy])
        for length in config.lengths
        for policy in policies
    ]
    fixed_point = {}
    harness = {}
    if config.binary_baseline or config.measurement_harness:
        fixed_point = observe_fixed_point_baseline(workload, config)
        if config.measurement_harness:
            harness = qualify_measurement_harness(
                workload, fixed_point, points, config.timeout_seconds
            )
    return {
        "schema": "sc-neurocore.stochastic-dot-sweep/v1",
        "workload": reported_workload,
        "config": reported_config,
        **({"classification": classification} if classification else {}),
        "accuracy": {"scope": _SCOPE, "interval": "per-interval Hoeffding over seed draws"},
        "seed_model": {
            "period": ENCODER_PERIOD,
            "draws_with_replacement": True,
            **({"phase_stride": phase_stride(encoder_count)} if "phase-spaced" in policies else {}),
        },
        "power": {
            "kind": "estimate",
            "input": "compact score RTL VCD switching over the full stimulus including reset",
            "energy_scope": "estimated dynamic power scaled by the post-reset window length",
        },
        "routing": "real route of the compact score interface for the first seed draw of each point",
        "points": points,
        "pareto_indices": _frontier(points),
        **({"binary_baseline": fixed_point} if fixed_point else {}),
        **({"measurement_harness": harness} if harness else {}),
    }
