# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native fixed-point hardware baseline for stochastic sweeps

"""Compile, simulate and route the integer dot product on the same workload."""

from __future__ import annotations

import tempfile
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any

from sc_neurocore.compiler._ir_equivalence_reference import RESET_CYCLES
from sc_neurocore.compiler.power_estimator import estimate_power
from sc_neurocore.compiler.proof_transforms import RtlArtifact
from sc_neurocore.safety_cert._stochastic_classification import fixed_point_scores
from sc_neurocore.safety_cert._stochastic_seed_model import Q88_SCALE
from sc_neurocore.safety_cert.dense_cosim import CosimError
from sc_neurocore.safety_cert.evidence_toolchain import run_target_feedback
from sc_neurocore.safety_cert.graph_cosim import prepare_graph_simulation
from sc_neurocore.safety_cert.stochastic_trace import (
    Cycle,
    capture_stochastic_trace,
    require_agreement,
)

if TYPE_CHECKING:
    from sc_neurocore.safety_cert._stochastic_sweep_trial import DotProductWorkload, SweepConfig

_OPERAND_BITS = Q88_SCALE.bit_length()
_PRODUCT_BITS = (Q88_SCALE**2).bit_length()
_FRACTION_BITS = 2 * (_OPERAND_BITS - 1)
_LATENCY = 2


class _DotGraph:
    """Construct one typed SSA graph with balanced exact summation."""

    def __init__(self) -> None:
        """Start the graph before any results are declared."""
        self.lines = ["sc.graph @binary_dot {"]

    def append(self, expression: str, bits: int) -> int:
        """Append an unsigned typed operation and return its result ID."""
        index = len(self.lines) - 1
        self.lines.append(f"  %{index} = {expression} : u{bits}")
        return index

    def add_tree(self, values: list[int], bits: int) -> int:
        """Sum products pairwise at a width that represents every legal sum."""
        while len(values) > 1:
            pairs = [
                self.append(f"sc.word add %{left}, %{right}", bits)
                for left, right in zip(values[::2], values[1::2], strict=False)
            ]
            if len(values) % 2:
                pairs.append(values[-1])
            values = pairs
        return values[0]

    def render(self, outputs: list[int]) -> str:
        """Expose the captured raw score for each output row."""
        ports = [f'  sc.output "score_{i}" %{value}' for i, value in enumerate(outputs)]
        return "\n".join([*self.lines, *ports, "}", ""])


def _graph(width: int, output_count: int, score_bits: int) -> str:
    """Use balanced exact arithmetic between registered operands and scores."""
    graph = _DotGraph()
    count = width * (1 + output_count)
    operands = [graph.append(f'sc.input "operand_{i}"', _OPERAND_BITS) for i in range(count)]
    captured = [graph.append(f"sc.word delay %{value}", _OPERAND_BITS) for value in operands]
    widened = [graph.append(f"sc.word resize %{value}", _PRODUCT_BITS) for value in captured]
    outputs = []
    for row in range(output_count):
        offset = width * (row + 1)
        products = [
            graph.append(f"sc.word mul %{widened[i]}, %{widened[offset + i]}", _PRODUCT_BITS)
            for i in range(width)
        ]
        if score_bits != _PRODUCT_BITS:
            products = [graph.append(f"sc.word resize %{p}", score_bits) for p in products]
        total = graph.add_tree(products, score_bits)
        outputs.append(graph.append(f"sc.word delay %{total}", score_bits))
    return graph.render(outputs)


def _stimulus(workload: DotProductWorkload) -> tuple[Cycle, ...]:
    """Hold one input and its runtime weights through the two post-reset clock edges."""
    weights = tuple(word for row in workload.weights for word in row)
    rows: list[Cycle] = []
    for vector in workload.inputs:
        inputs = vector + weights
        rows.extend(Cycle(0, inputs) for _ in range(RESET_CYCLES))
        rows.extend(Cycle(1, inputs) for _ in range(_LATENCY))
    return (*rows, rows[-1])


def _require_exact_scores(
    scores: tuple[tuple[int, ...], ...], workload: DotProductWorkload
) -> None:
    """Refuse sampled RTL scores that differ from the exact integer dot products.

    Parameters
    ----------
    scores : tuple of tuple of int
        Raw scores read from the registered outputs, one row per input vector.
    workload : DotProductWorkload
        Raw Q8.8 inputs and weights the scores were computed from.

    Raises
    ------
    CosimError
        Any sampled score differs from the exact dot product.
    """
    if scores != fixed_point_scores(workload.inputs, workload.weights):
        raise CosimError("fixed-point RTL scores disagree with exact raw dot products")


def observe_fixed_point_baseline(
    workload: DotProductWorkload, config: SweepConfig
) -> dict[str, Any]:
    """Qualify registered integer dot products through the native and Icarus flows."""
    from sc_neurocore_engine import parse_ir

    width = len(workload.inputs[0])
    score_bits = (width * Q88_SCALE**2).bit_length()
    graph = parse_ir(_graph(width, len(workload.weights), score_bits))
    artifact = RtlArtifact.emit(graph)
    reference, _ = prepare_graph_simulation(artifact)
    stimulus = _stimulus(workload)
    with tempfile.TemporaryDirectory(prefix="scn-binary-dot-") as directory:
        work = Path(directory)
        activity = work / "activity.vcd"
        simulation = capture_stochastic_trace(
            artifact.name,
            reference,
            artifact.verilog,
            stimulus,
            activity_path=activity,
            timeout_seconds=config.timeout_seconds,
        )
        require_agreement(simulation, "fixed-point RTL")
        case_cycles = RESET_CYCLES + _LATENCY
        scores = simulation.rtl[case_cycles - 1 : -1 : case_cycles]
        _require_exact_scores(scores, workload)
        power = estimate_power(
            artifact.verilog,
            freq_mhz=config.clock_mhz,
            vdd=config.voltage,
            process_nm=config.process_nm,
            spike_rate_hz=0,
            activity_vcd=activity,
            vcd_time_units_per_cycle=10_000,
        )
        route = run_target_feedback(
            graph,
            work,
            target=config.target,
            clock_mhz=config.clock_mhz,
            timeout_seconds=config.timeout_seconds,
        )
        route.get("synthesis", {}).pop("report", None)
    return {
        "verdict": route["verdict"],
        "score_bits": score_bits,
        "score_fraction_bits": _FRACTION_BITS,
        "post_reset_latency_cycles": _LATENCY,
        "simulated_cycles": len(stimulus),
        "scores": scores,
        "ir": artifact.ir_text,
        "rtl": artifact.verilog,
        "ir_sha256": sha256(artifact.ir_text.encode()).hexdigest(),
        "rtl_sha256": sha256(artifact.verilog.encode()).hexdigest(),
        "simulator": simulation.simulator,
        "route": route,
        "modeled_dynamic_mw": power.dynamic_mw,
        "power_kind": "estimate",
        "power_scope": "RTL VCD switching over the fixed-point stimulus including resets",
    }
