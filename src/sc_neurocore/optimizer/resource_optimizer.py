# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA resource fitting

"""Assess an FPGA resource estimate or fit a compiled design using routing evidence."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np

from sc_neurocore.compression.pruning import prune_weights
from sc_neurocore.compression.quantization import quantize_weights
from sc_neurocore.energy.estimator import estimate
from sc_neurocore.energy.fpga_models import TARGETS
from sc_neurocore.studio.resource_feedback import (
    ICE40_UP5K_LOGIC_CELLS,
    PASS,
    UNDETERMINED,
    VIOLATION,
    run_resource_feedback,
)

if TYPE_CHECKING:
    from sc_neurocore_engine.ir import ScGraph

WeightArrays = list[np.ndarray[Any, Any]]

_PRUNE_THRESHOLDS = (0.003, 0.009, 0.027, 0.081, 0.243, 0.729)
_QUANTISATION_BITS = (14, 12, 10, 8, 6, 4)
_UP5K_TARGET = "ice40:UP5K"


@dataclass
class OptimizationStep:
    """One accepted change and its measured resource use before and after."""

    action: str
    luts_before: int
    luts_after: int
    sparsity: float
    bitstream_length: int
    logic_cells_before: int | None = None
    logic_cells_after: int | None = None


@dataclass
class OptimizationResult:
    """Fit outcome with the selected weights and, if compiled, the exact IR graph.

    Shape-based results contain an estimate and have no routing evidence.
    Compiled results retain the device checks and may lack counts if the tool
    fails before measurement. In that case the missing counts are None.
    The compiled LUT percentage is mapped LUT use against the nominal LUT
    capacity. Packed core logic cells are reported separately and the
    routing checks use the packed usage.
    """

    fits: bool
    target: str
    final_luts: int | None
    target_luts: int
    utilization_pct: float | None
    final_bitstream_length: int
    final_sparsity: float
    steps: list[OptimizationStep] = field(default_factory=list)
    optimized_weights: WeightArrays = field(default_factory=list, repr=False)
    reason: str = ""
    final_logic_cells: int | None = None
    compiled_graph: ScGraph | None = field(default=None, repr=False)
    routing_evidence: Mapping[str, object] | None = field(default=None, repr=False)

    def summary(self) -> str:
        """Render the verdict, resource counts and any accepted changes.

        Returns
        -------
        str
            Fit summary with missing measurements marked unavailable.
        """
        lut_line = "  LUTs: unavailable"
        if self.final_luts is not None and self.utilization_pct is not None:
            lut_line = (
                f"  LUTs: {self.final_luts:,} / {self.target_luts:,} ({self.utilization_pct:.1f}%)"
            )
        verdict = "YES" if self.fits else "NO"
        if (
            self.routing_evidence is not None
            and self.routing_evidence.get("verdict") == UNDETERMINED
        ):
            verdict = "UNDETERMINED"
        lines = [
            f"Resource Optimization: {self.target}",
            f"  Fits: {verdict}",
            lut_line,
            f"  Bitstream length: {self.final_bitstream_length}",
            f"  Sparsity: {self.final_sparsity:.1%}",
            f"  Steps taken: {len(self.steps)}",
        ]
        if self.final_logic_cells is not None:
            lines.append(f"  Core logic cells: {self.final_logic_cells:,} / {self.target_luts:,}")
        for step in self.steps:
            lines.append(f"    {step.action}: {step.luts_before:,} -> {step.luts_after:,} LUTs")
        if self.reason:
            lines.append(f"  {self.reason}")
        return "\n".join(lines)


def _sparsity(weights: WeightArrays) -> float:
    """Return the fraction of weights that are zero, with empty data at zero."""
    count = sum(weight.size for weight in weights)
    nonzero = sum(np.count_nonzero(weight) for weight in weights)
    return (count - nonzero) / max(count, 1)


def _lut_count(feedback: dict[str, Any]) -> int | None:
    """Read mapped four-input LUTs, distinguishing zero from absent synthesis."""
    synthesis = feedback.get("synthesis")
    if synthesis is None:
        return None
    return int(synthesis["cells"].get("SB_LUT4", 0))


def _fit_compiled_graph(
    weights: WeightArrays,
    length: int,
    graph_factory: Callable[[WeightArrays, int], ScGraph],
    clock_mhz: int,
    timeout_seconds: float,
    max_iterations: int,
) -> OptimizationResult:
    """Select a smaller compiled graph only after the named device checks pass."""
    baseline = graph_factory([weight.copy() for weight in weights], length)
    baseline_report = run_resource_feedback(
        baseline, clock_mhz=clock_mhz, timeout_seconds=timeout_seconds
    )
    selected_graph, selected_report = baseline, baseline_report
    selected_weights = weights
    baseline_logic = baseline_report.get("core_logic_cells")
    baseline_luts = _lut_count(baseline_report)
    steps: list[OptimizationStep] = []
    reason = "The original graph passes the device checks."
    if baseline_report["verdict"] == VIOLATION:
        reason = "No tested transformation produced a smaller graph that passes the device checks."
    elif baseline_report["verdict"] != PASS:
        reason = "Device fit is undetermined. The original graph was retained."

    if (
        baseline_report["verdict"] == VIOLATION
        and baseline_logic is not None
        and baseline_luts is not None
    ):
        baseline_rtl, _ = baseline.emit_sv_with_report(_UP5K_TARGET, clock_mhz)
        seen = {baseline_rtl}
        prune_attempts = len(_PRUNE_THRESHOLDS)
        total_attempts = prune_attempts + len(_QUANTISATION_BITS)
        for index in range(min(max_iterations, total_attempts)):
            if index < prune_attempts:
                threshold = _PRUNE_THRESHOLDS[index]
                candidate_weights, _ = prune_weights(weights, threshold=threshold)
                action = f"Prune weights at {threshold:.3f}"
            else:
                bits = _QUANTISATION_BITS[index - prune_attempts]
                candidate_weights = quantize_weights(weights, bits=bits)
                action = f"Quantise weight values to {bits} bits"

            candidate = graph_factory([weight.copy() for weight in candidate_weights], length)
            rtl, _ = candidate.emit_sv_with_report(_UP5K_TARGET, clock_mhz)
            if rtl in seen:
                continue
            seen.add(rtl)
            report = run_resource_feedback(
                candidate, clock_mhz=clock_mhz, timeout_seconds=timeout_seconds
            )
            logic = report.get("core_logic_cells")
            luts = _lut_count(report)
            if (
                report["verdict"] == PASS
                and logic is not None
                and logic < baseline_logic
                and luts is not None
            ):
                selected_graph, selected_report = candidate, report
                selected_weights = candidate_weights
                steps.append(
                    OptimizationStep(
                        action,
                        baseline_luts,
                        luts,
                        _sparsity(candidate_weights),
                        length,
                        baseline_logic,
                        logic,
                    )
                )
                reason = (
                    "The selected graph uses fewer core logic cells and passes the device checks."
                )
                break

    final_luts = _lut_count(selected_report)
    return OptimizationResult(
        fits=selected_report["verdict"] == PASS,
        target=_UP5K_TARGET,
        final_luts=final_luts,
        target_luts=ICE40_UP5K_LOGIC_CELLS,
        utilization_pct=(
            100.0 * final_luts / ICE40_UP5K_LOGIC_CELLS if final_luts is not None else None
        ),
        final_bitstream_length=length,
        final_sparsity=_sparsity(selected_weights),
        steps=steps,
        optimized_weights=selected_weights,
        reason=reason,
        final_logic_cells=selected_report.get("core_logic_cells"),
        compiled_graph=selected_graph,
        routing_evidence=selected_report,
    )


def fit_to_target(
    layer_sizes: list[tuple[int, int]],
    weights: WeightArrays,
    target: str = "ice40",
    max_iterations: int = 10,
    min_bitstream_length: int = 32,
    initial_bitstream_length: int = 256,
    *,
    graph_factory: Callable[[WeightArrays, int], ScGraph] | None = None,
    clock_mhz: int = 12,
    timeout_seconds: float | None = None,
) -> OptimizationResult:
    """Fit a compiled FPGA design or assess a shape-based resource estimate.

    With no graph factory, return the estimated fit and preserve the design.
    The estimator's resource counts depend on the layer sizes. With a graph
    factory, test progressively pruned and quantised weight values against
    the original graph. Return the first smaller graph that passes the real
    synthesis, package, capacity and timing checks. The bitstream length is
    held fixed. FPGA fit does not measure the model's accuracy after pruning
    or quantisation.

    Parameters
    ----------
    layer_sizes : list[tuple[int, int]]
        Input and neuron counts used by the shape-based estimator. For a
        compiled fit the factory determines the actual graph.
    weights : WeightArrays
        Layer weight values. The result owns copies of the selected weights.
    target : str, default="ice40"
        Legacy estimator target such as "ice40" (HX8K), "ecp5", "artix7"
        or "zynq", or "ice40:UP5K" with a graph factory.
    max_iterations : int, default=10
        Maximum candidate attempts for a compiled fit. Zero measures only
        the original graph.
    min_bitstream_length : int, default=32
        Retained for compatibility with existing callers.
    initial_bitstream_length : int, default=256
        The unchanged bitstream length for materialising all graphs.
    graph_factory : Callable[[WeightArrays, int], ScGraph] | None, default=None
        Deterministic builder taking layer weight values and bitstream length
        and returning a verified SC IR graph for the same model topology.
        The factory determines constant vs. runtime weights and physical word
        geometry. Numeric quantisation alone does not narrow an RTL port.
    clock_mhz : int, default=12
        Required clock frequency in MHz for the compiled fit.
    timeout_seconds : float | None, default=None
        Positive per-tool timeout for synthesis and routing, required with a
        graph factory.

    Returns
    -------
    OptimizationResult
        The selected weights, verdict and resource evidence, with the exact
        selected graph for a compiled fit.

    Raises
    ------
    ValueError
        For invalid estimate arguments, or a compiled fit with an unsupported
        target or invalid tool settings.
    """
    owned_weights = [weight.copy() for weight in weights]
    if graph_factory is not None:
        if target != _UP5K_TARGET:
            raise ValueError(f"compiled fitting requires target={_UP5K_TARGET!r}")
        if (
            timeout_seconds is None
            or isinstance(timeout_seconds, bool)
            or not np.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("compiled fitting requires a finite positive timeout_seconds")
        if (
            any(
                isinstance(value, bool)
                for value in (max_iterations, clock_mhz, initial_bitstream_length)
            )
            or max_iterations < 0
            or clock_mhz <= 0
            or initial_bitstream_length <= 0
        ):
            raise ValueError(
                "compiled fitting requires non-negative attempts and positive clock and length"
            )
        return _fit_compiled_graph(
            owned_weights,
            initial_bitstream_length,
            graph_factory,
            clock_mhz,
            timeout_seconds,
            max_iterations,
        )

    report = estimate(layer_sizes, target=target, bitstream_length=initial_bitstream_length)
    reason = (
        "Fit judged by the layer-size estimate."
        if report.fits_on_target
        else f"The layer-size estimate {report.overrun()}. Design left unchanged."
    )
    return OptimizationResult(
        fits=report.fits_on_target,
        target=target,
        final_luts=report.total_luts,
        target_luts=TARGETS[target].total_luts,
        utilization_pct=report.utilization_pct,
        final_bitstream_length=initial_bitstream_length,
        final_sparsity=_sparsity(owned_weights),
        optimized_weights=owned_weights,
        reason=reason,
    )
