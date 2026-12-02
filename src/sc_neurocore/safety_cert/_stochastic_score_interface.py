# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Observable and compact stochastic dot-product graphs

"""Generate diagnostic and exposed-score graphs and verify their observed projection."""

from __future__ import annotations

from collections.abc import Sequence

from sc_neurocore.safety_cert._dot_sweep_graph import DotGraph
from sc_neurocore.safety_cert._stochastic_seed_model import Q88_SCALE
from sc_neurocore.safety_cert.dense_cosim import CosimError

_OPERAND_BITS = Q88_SCALE.bit_length()


def dot_graph_text(length: int, seeds: tuple[int, ...], width: int, *, compact: bool) -> str:
    """Emit the same stochastic kernel with tap ports or compact raw-score ports."""
    count = len(seeds)
    graph = DotGraph("stochastic_scores" if compact else "stochastic_dot")
    type_name = f"u{_OPERAND_BITS}" if compact else "rate"
    operands = [graph.append(f'sc.input "operand_{i}"', type_name) for i in range(count)]
    if compact:
        extended = [graph.append(f"sc.word resize %{i}", "u16") for i in operands]
        operands = [graph.append(f"sc.word bitcast %{i}", "rate") for i in extended]
    encoders = [
        graph.append(f"sc.encode %{operand}, length={length}, seed={seed}", f"bitstream<{length}>")
        for operand, seed in zip(operands, seeds, strict=True)
    ]
    terms = [
        graph.append(f"sc.and %{encoders[i % width]}, %{weight}", "bitstream")
        for i, weight in enumerate(encoders[width:])
    ]
    counts = [graph.append(f"sc.popcount %{term}", "u64") for term in terms]
    if not compact:
        taps = encoders + terms + counts
        return graph.render([f"observe_{i}" for i in taps], taps)
    score_bits = (width * length).bit_length()
    narrowed = [graph.append(f"sc.word resize %{i}", f"u{score_bits}") for i in counts]
    scores = [
        graph.add_tree(narrowed[start : start + width], score_bits)
        for start in range(0, len(narrowed), width)
    ]
    return graph.render([f"score_{i}" for i in range(len(scores))], scores)


def sum_counts(counts: tuple[int, ...], width: int) -> tuple[int, ...]:
    """Project row-major product counts to the raw dot-product scores."""
    return tuple(sum(counts[i : i + width]) for i in range(0, len(counts), width))


def verify_projection(
    diagnostic: Sequence[tuple[int, ...]],
    compact: Sequence[tuple[int, ...]],
    term_count: int,
    width: int,
) -> None:
    """Require the emitted compact outputs to equal the diagnostic projection on every edge."""
    for cycle, (taps, observed) in enumerate(zip(diagnostic, compact, strict=True)):
        if sum_counts(taps[-term_count:], width) != observed:
            raise CosimError(
                f"compact scores disagree with the diagnostic projection at cycle {cycle}"
            )
