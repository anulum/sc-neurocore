# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fixed-point event trials in generated C and Rust

"""Lower post-integration thresholds without changing the caller's random state."""

from __future__ import annotations

from ...neurons.equation_builder import EquationNeuron
from ..c_fixed_emitter import _emit_c_fixed_expr, kernel_accumulator_type
from ..verilog_compiler_config import Q88


def _probability(neuron: EquationNeuron) -> str:
    """Use the same hazard conversion and multiplication order as registered RTL."""
    if neuron.detection == "poisson":
        if not neuron.probability_expression:
            raise ValueError("Poisson compilation requires a probability expression")
        return neuron.probability_expression
    if not neuron.rate_expression:
        raise ValueError("escape-rate compilation requires a rate expression")
    return f"1.0 - exp(-(({neuron.rate_expression}) * {neuron.dt!r}))"


def _trial(probability: str, statements: list[str], q: Q88, language: str) -> str:
    """Advance unconditionally and compare exact integer products in the accumulator.

    For nonzero samples, sample < 1 + floor(65535 * p) is equivalent to
    sample * 2**fraction <= 65535 * encoded_p. This also handles p outside
    [0, 1]. Narrow the probability first, just like the signed RTL wire.
    """
    acc = kernel_accumulator_type(q.data_width, language)
    feedback = "(_s ^ (_s >> 2) ^ (_s >> 3) ^ (_s >> 5)) & 1"
    if language == "rust":
        statements.extend(
            [
                f"let _probability = sc_wrap(({probability}) as {acc}, WORD_BITS);",
                "let mut _s = self.threshold_lfsr;",
                "for _ in 0..8 {",
                f"    _s = (_s >> 1) | (({feedback}) << 15);",
                "}",
                "self.threshold_lfsr = _s;",
            ]
        )
        return f"((_s as {acc}) << FRAC_BITS) <= _probability * 65535"
    statements.extend(
        [
            f"{acc} _probability = sc_wrap({probability}, WORD_BITS);",
            "uint16_t _s = s->threshold_lfsr;",
            "for (int _advance = 0; _advance < 8; ++_advance) {",
            f"    _s = (uint16_t)((_s >> 1) | (({feedback}) << 15));",
            "}",
            "s->threshold_lfsr = _s;",
        ]
    )
    return f"((({acc})_s) << FRAC_BITS) <= _probability * 65535"


def _lower_threshold(
    neuron: EquationNeuron,
    candidates: dict[str, str],
    parameters: dict[str, int],
    q: Q88,
    language: str,
    tables: dict[str, list[int]],
    lut: int,
) -> tuple[str, list[str], int]:
    """Emit one predicate or one LFSR16 trial against the pre-reset candidate."""
    stochastic = neuron._stochastic_threshold_enabled
    source = _probability(neuron) if stochastic else neuron.threshold_expr
    if not source:
        return "", [], lut
    result, statements, extra, _, lut, _ = _emit_c_fixed_expr(
        source, candidates, parameters, q, lang=language, lut_start=lut, condition=not stochastic
    )
    tables.update(extra)
    if stochastic:
        result = _trial(result, statements, q, language)
    return result, statements, lut


def _describe_trial(neuron: EquationNeuron, arithmetic: dict[str, object]) -> None:
    """Report the threshold stream separately from any counter-based expression draws."""
    if not neuron._stochastic_threshold_enabled:
        return
    stream = (
        f"LFSR16 reset seed {neuron.stochastic_rng_initial_seed}, taps 0, 2, 3, 5, "
        "eight right shifts per step before sampling"
    )
    if neuron.uses_random_draws:
        stream += f". Independent expression draws: {arithmetic['randomness']}"
    arithmetic["randomness"] = stream
    arithmetic["threshold_detection"] = (
        f"{neuron.detection}: evaluate {_probability(neuron)} on the integrated candidate, "
        "narrow to the signed word and fire when sample * 2**fraction <= 65535 * probability_code"
    )
