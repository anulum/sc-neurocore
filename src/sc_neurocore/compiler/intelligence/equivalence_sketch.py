# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Formal equivalence sketch

"""Outline of an equivalence argument between ODE and RTL.

This writes down the analytic argument (an estimate of the fixed-point error and SVA
assertion templates) that a compiled module tracks its source ODE. It reads no RTL and
proves nothing.
For a *machine-checked* RTL↔RTL proof that a generated module matches an
independent reference for every input up to a bounded depth — actually running a
miter through SymbiYosys — use
:func:`sc_neurocore.compiler.equivalence_check.prove_equivalence`.
"""

from __future__ import annotations

from dataclasses import dataclass

from sc_neurocore.hdl_gen._ident import checked_states, comment_text, sanitize_ident


@dataclass
class EquivalenceSketch:
    """Outline of an equivalence argument between ODE and RTL.

    Attributes
    ----------
    module_name : str
        Module under verification.
    equations : dict[str, str]
        Source ODE equations.
    assertions : list[str]
        SVA templates that compare the signed words ``<state>_next`` and ``<state>_ref``; the
        reader's own bench declares them. The bound is one bit wider than the words, so their
        difference does not wrap.
    proof_steps : list[str]
        Human-readable steps of the argument.
    quantisation_bound : float
        Estimate of the error of one step, one least significant bit for each operation.
    """

    module_name: str
    equations: dict[str, str]
    assertions: list[str]
    proof_steps: list[str]
    quantisation_bound: float


def generate_equivalence_sketch(
    module_name: str,
    equations: dict[str, str],
    *,
    data_width: int = 16,
    fraction: int = 8,
) -> EquivalenceSketch:
    """Generate the outline of an equivalence argument for ODE→RTL translation.

    The estimate counts the operations of the equations. The circuit cuts the bits below the
    format, so one operation loses less than one least significant bit. A factor above 1 enlarges
    an earlier error, which the estimate does not follow.

    Parameters
    ----------
    module_name : str
        Module name.
    equations : dict[str, str]
        ODE equations.
    data_width : int, default=16
        Fixed-point total width.
    fraction : int, default=8
        Fractional bits.

    Returns
    -------
    EquivalenceSketch
        Steps, estimate and assertion templates.
    """
    module_name = sanitize_ident(module_name, "module name")
    checked_states(equations)
    lsb = 2.0 ** (-fraction)
    max_val = 2.0 ** (data_width - fraction - 1) - lsb
    q_bound = lsb  # the datapath truncates

    proof_steps = [
        f"1. Source ODE: {len(equations)} state variable(s)",
    ]
    for sv, expr in equations.items():
        proof_steps.append(f"   {sv}' = {comment_text(expr)}")

    proof_steps.extend(
        [
            f"2. Fixed-point format: Q{data_width - fraction - 1}.{fraction} "
            f"({data_width}-bit, LSB = {lsb})",
            f"3. The circuit truncates: the error of one operation is below ε = {q_bound}",
            f"4. Range: [{-max_val - lsb}, {max_val}]",
            "5. Assumption: no factor above 1 enlarges an earlier error",
            "6. Then N operations together stay below N × ε",
        ]
    )

    # Count operations for error accumulation
    total_ops = 0
    for expr in equations.values():
        total_ops += expr.count("+") + expr.count("-")
        total_ops += expr.count("*") + expr.count("/")

    accumulated_bound = total_ops * q_bound
    proof_steps.append(
        f"7. Total operations: {total_ops}, accumulated estimate: {accumulated_bound:.2e}"
    )
    proof_steps.append(
        f"8. CONCLUSION: estimated error of one step ε_total = {accumulated_bound:.2e}; "
        "a proof or a co-simulation has to confirm it"
    )

    # A sized bound widens both words before they are subtracted.
    bound = f"{max(data_width, total_ops.bit_length()) + 1}'sd{total_ops}"
    assertions = []
    for sv in equations:
        assertions.append(
            f"assert property (@(posedge clk) disable iff (rst) "
            f"{sv}_next - {sv}_ref <= {bound} && {sv}_ref - {sv}_next <= {bound});"
        )

    return EquivalenceSketch(
        module_name=module_name,
        equations=equations,
        assertions=assertions,
        proof_steps=proof_steps,
        quantisation_bound=accumulated_bound,
    )
