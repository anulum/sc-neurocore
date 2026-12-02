# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Stochastic sweep workload and trial capture

"""Compile, stimulate and measure one seed draw of a stochastic dot-product workload."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from typing import Any

from sc_neurocore.compiler._ir_equivalence_reference import RESET_CYCLES
from sc_neurocore.compiler.guarantee_summary import summarize_ir_text
from sc_neurocore.compiler.power_estimator import estimate_power
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from sc_neurocore.safety_cert._stochastic_classification import Classification, classify_scores
from sc_neurocore.safety_cert._stochastic_score_interface import (
    dot_graph_text,
    sum_counts,
    verify_projection,
)
from sc_neurocore.safety_cert._stochastic_seed_model import (
    DEFAULT_SEED_POLICIES,
    ENCODER_PERIOD,
    Q88_SCALE,
    SEED_POLICIES,
)
from sc_neurocore.safety_cert.dense_cosim import CosimError
from sc_neurocore.safety_cert.evidence_toolchain import ROUTE_TARGETS, run_target_feedback
from sc_neurocore.safety_cert.graph_cosim import prepare_graph_simulation
from sc_neurocore.safety_cert.stochastic_error import (
    ProductError,
    measure_stochastic_product,
)
from sc_neurocore.safety_cert.stochastic_trace import (
    Cycle,
    capture_stochastic_trace,
    require_agreement,
)


@dataclass(frozen=True, slots=True)
class DotProductWorkload:
    """Fixed Q8.8 input vectors and row-major unipolar weight vectors.

    Words in [0, 256] encode probabilities in [0, 1]. Each weight row
    defines one output. Output density is the mean of its term densities.
    Optional labels give the expected output index for each input vector.
    """

    inputs: tuple[tuple[int, ...], ...]
    weights: tuple[tuple[int, ...], ...]
    labels: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        """Require rectangular input and weight tables of the same nonzero width."""
        if not self.inputs or not self.weights or not self.inputs[0]:
            raise ValueError("inputs and weights must contain nonempty vectors")
        width = len(self.inputs[0])
        if any(len(row) != width for row in (*self.inputs, *self.weights)):
            raise ValueError("every input and weight vector must have the same width")
        if any(
            type(word) is not int or not 0 <= word <= Q88_SCALE
            for row in (*self.inputs, *self.weights)
            for word in row
        ):
            raise ValueError("workload words must be Q8.8 integers in [0, 256]")
        if self.labels is not None and (
            len(self.weights) < 2
            or len(self.labels) != len(self.inputs)
            or any(
                type(label) is not int or not 0 <= label < len(self.weights)
                for label in self.labels
            )
        ):
            raise ValueError("labels require two or more outputs and one valid index per input")

    @classmethod
    def from_json(cls, value: object) -> DotProductWorkload:
        """Parse the input and weight matrices and any supplied class labels."""
        if not isinstance(value, dict) or value.keys() not in (
            {"inputs", "weights"},
            {"inputs", "weights", "labels"},
        ):
            raise ValueError("workload must contain inputs, weights and optionally labels")
        inputs = _vectors(value["inputs"])
        weights = _vectors(value["weights"])
        labels: tuple[int, ...] | None = None
        if "labels" in value:
            raw_labels = value["labels"]
            if not isinstance(raw_labels, list):
                raise ValueError("workload labels must be a JSON array")
            labels = tuple(raw_labels)
        return cls(inputs, weights, labels)


def _vectors(value: object) -> tuple[tuple[int, ...], ...]:
    """Decode a JSON matrix without coercing fractional values or booleans."""
    if not isinstance(value, list) or any(not isinstance(row, list) for row in value):
        raise ValueError("workload tables must be JSON arrays of arrays")
    return tuple(tuple(row) for row in value)


@dataclass(frozen=True, slots=True)
class SweepConfig:
    """Experiment and estimated-power parameters shared by all sweep points.

    Confidence applies per reported seed-mean interval. The empirical bias
    limit compares absolute observed mean bias at each workload vector and
    operand. Target, clock and tool timeout govern real representative routing.
    Voltage and process size configure the dynamic-power model.
    The optional minimum accuracy uses the seed-mean interval on labelled workloads.
    The policy order controls design ordering and defaults to separate and shared seeds.
    The optional binary baseline compiles the same raw operands as an integer dot product.
    The measurement harness verifies a common serial trigger and score readout for both cores.
    """

    lengths: tuple[int, ...]
    trials: int = 16
    seed: int = 37315
    confidence: float = 0.95
    max_encoder_bias: float = 0.10
    target: str = "ecp5"
    clock_mhz: int = 12
    voltage: float = 1.1
    process_nm: int = 40
    timeout_seconds: float = 180
    minimum_accuracy: float | None = None
    seed_policies: tuple[str, ...] = DEFAULT_SEED_POLICIES
    binary_baseline: bool = False
    measurement_harness: bool = False

    def __post_init__(self) -> None:
        """Refuse ambiguous sampling plans and invalid physical model parameters."""
        if (
            not self.lengths
            or len(set(self.lengths)) != len(self.lengths)
            or any(
                type(length) is not int or not 1 <= length <= ENCODER_PERIOD
                for length in self.lengths
            )
        ):
            raise ValueError("lengths must be distinct integers in [1, 65535]")
        if type(self.trials) is not int or self.trials < 2 or not 0 < self.confidence < 1:
            raise ValueError("at least two trials and a confidence in (0, 1) are required")
        if (
            not self.seed_policies
            or any(policy not in SEED_POLICIES for policy in self.seed_policies)
            or len(set(self.seed_policies)) != len(self.seed_policies)
        ):
            raise ValueError("seed policies must be known, nonempty and distinct")
        if not 0 <= self.max_encoder_bias <= 1:
            raise ValueError("maximum encoder bias must be in [0, 1]")
        if self.minimum_accuracy is not None and (
            isinstance(self.minimum_accuracy, bool) or not 0 <= self.minimum_accuracy <= 1
        ):
            raise ValueError("minimum accuracy must be in [0, 1]")
        if (
            self.target not in ROUTE_TARGETS
            or type(self.clock_mhz) is not int
            or self.clock_mhz < 1
            or not math.isfinite(self.voltage)
            or self.voltage <= 0
            or type(self.process_nm) is not int
            or self.process_nm < 1
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("invalid routing target, clock, process, voltage or timeout")


@dataclass(frozen=True, slots=True)
class _Trial:
    """One seed draw and the exact evidence from all workload windows."""

    seeds: tuple[int, ...]
    ir_sha256: str
    rtl_sha256: str
    score_ir_sha256: str
    score_rtl_sha256: str
    simulator: dict[str, str]
    term_errors: tuple[tuple[ProductError, ...], ...]
    dot_errors: tuple[tuple[float, ...], ...]
    estimated_dynamic_mw: float
    simulated_toggle_rate: float
    classification: Classification | None


def _stimulus(workload: DotProductWorkload, length: int) -> tuple[Cycle, ...]:
    """Hold operands during each measured window, resetting between input vectors."""
    weights = tuple(word for row in workload.weights for word in row)
    rows = tuple(
        row
        for vector in workload.inputs
        for row in (
            *(Cycle(0, vector + weights) for _ in range(RESET_CYCLES)),
            *(Cycle(1, vector + weights) for _ in range(2 * length)),
        )
    )
    return (*rows, Cycle(1, workload.inputs[-1] + weights))


_POPCOUNT_REFUSAL = "RTL popcount disagrees with the measured stochastic window"


def _measure_windows(
    trace: Sequence[tuple[int, ...]], workload: DotProductWorkload, length: int
) -> tuple[tuple[tuple[ProductError, ...], ...], tuple[tuple[int, ...], ...]]:
    """Read aligned product errors and committed output counts for each input."""
    width = len(workload.inputs[0])
    weights = tuple(word for row in workload.weights for word in row)
    measurements = []
    output_scores = []
    for index, inputs in enumerate(workload.inputs):
        # The first count includes a reset value. On the last edge of the
        # second window, the committed count consumes the preceding N bits.
        start = index * (2 * length + RESET_CYCLES) + RESET_CYCLES
        commit_edge = start + 2 * length - 1
        streams = tuple(zip(*trace[start + length - 1 : commit_edge], strict=True))
        products_start = width + len(weights)
        counts = trace[commit_edge][products_start + len(weights) :]
        if counts != tuple(
            sum(stream) for stream in streams[products_start : products_start + len(weights)]
        ):
            # Named invariant (owner ruling 2026-12-01): the trace has already matched the
            # independent reference cycle by cycle (require_agreement), and the reference commits
            # each window's accumulated AND bits as its count. Whether this holds depends only on
            # the window length and the stimulus shape, never on input values, so no workload
            # reaches the refusal: it guards this module's own window indexing.
            raise CosimError(_POPCOUNT_REFUSAL)  # pragma: no cover - named invariant
        output_scores.append(sum_counts(counts, width))
        measurements.append(
            tuple(
                measure_stochastic_product(
                    streams[i % width],
                    streams[width + i],
                    streams[products_start + i],
                    left_probability=inputs[i % width] / Q88_SCALE,
                    right_probability=weight / Q88_SCALE,
                )
                for i, weight in enumerate(weights)
            )
        )
    return tuple(measurements), tuple(output_scores)


def _observe_trial(
    workload: DotProductWorkload,
    config: SweepConfig,
    length: int,
    seeds: tuple[int, ...],
    *,
    route: bool,
) -> tuple[_Trial, dict[str, Any] | None, dict[str, Any] | None]:
    """Compile, co-simulate, estimate switching power and route the selected representative."""
    from sc_neurocore_engine import parse_ir

    width = len(workload.inputs[0])
    artifact = RtlArtifact.emit(parse_ir(dot_graph_text(length, seeds, width, compact=False)))
    score_graph = parse_ir(dot_graph_text(length, seeds, width, compact=True))
    score_artifact = RtlArtifact.emit(score_graph)
    score_reference, _ = prepare_graph_simulation(score_artifact)
    reference, _ = prepare_graph_simulation(artifact)
    rows = _stimulus(workload, length)
    with tempfile.TemporaryDirectory(prefix="scn-sweep-") as directory:
        work = Path(directory)
        activity = work / "activity.vcd"
        simulation = capture_stochastic_trace(
            artifact.name,
            reference,
            artifact.verilog,
            rows,
            activity_path=None,
            timeout_seconds=config.timeout_seconds,
        )
        require_agreement(simulation, "sweep RTL")
        compact = capture_stochastic_trace(
            score_artifact.name,
            score_reference,
            score_artifact.verilog,
            rows,
            activity_path=activity,
            timeout_seconds=config.timeout_seconds,
        )
        require_agreement(compact, "compact RTL")
        verify_projection(simulation.rtl, compact.rtl, width * len(workload.weights), width)
        power = estimate_power(
            score_artifact.verilog,
            freq_mhz=config.clock_mhz,
            vdd=config.voltage,
            process_nm=config.process_nm,
            spike_rate_hz=0,
            activity_vcd=activity,
            vcd_time_units_per_cycle=10_000,
        )
        routed = (
            run_target_feedback(
                score_graph,
                work,
                target=config.target,
                clock_mhz=config.clock_mhz,
                timeout_seconds=config.timeout_seconds,
            )
            if route
            else None
        )
        score_ir_sha = sha256(score_artifact.ir_text.encode()).hexdigest()
        score_rtl_sha = sha256(score_artifact.verilog.encode()).hexdigest()
        if routed is not None:
            routed.get("synthesis", {}).pop("report", None)
            routed["score_interface"] = {
                "ir": score_artifact.ir_text,
                "rtl": score_artifact.verilog,
                "ir_sha256": score_ir_sha,
                "rtl_sha256": score_rtl_sha,
                "port_bits": sum(port.width for port in score_reference.ports),
                "diagnostic_port_bits": sum(port.width for port in reference.ports),
                "verified_rising_edges": len(rows),
            }
    terms, scores = _measure_windows(simulation.rtl, workload, length)
    if routed is not None:
        routed["score_interface"]["scores"] = scores
    dot_errors = tuple(
        tuple(
            fmean(term.signed_error for term in row[start : start + width])
            for start in range(0, len(row), width)
        )
        for row in terms
    )
    trial = _Trial(
        seeds,
        sha256(artifact.ir_text.encode()).hexdigest(),
        sha256(simulation.simulation_source.encode()).hexdigest(),
        score_ir_sha,
        score_rtl_sha,
        simulation.simulator,
        terms,
        dot_errors,
        power.dynamic_mw,
        power.toggle_rate,
        classify_scores(scores, workload.labels) if workload.labels is not None else None,
    )
    return (
        trial,
        routed,
        (summarize_ir_text(artifact.name, artifact.ir_text, artifact) if route else None),
    )
