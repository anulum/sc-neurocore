# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — authored equation bindings and intrinsic lowering

"""Validate authored function names before introducing compiler-owned intrinsics."""

from __future__ import annotations

import ast
from collections.abc import Iterator

from ..neurons.equation_builder import EquationNeuron
from ..refusals import AuthoredRefusal
from .diffusion_noise import lower_diffusion_noise
from .equation_state import lower_held_state
from .expr_lut_tables import check_call_bindings
from .fixed_expression_ranges import native_denominator_range
from .philox_threshold import lower_philox_threshold
from .verilog_compiler_config import Q88


def equation_expressions(neuron: EquationNeuron) -> Iterator[tuple[str, str]]:
    """Yield model expressions and their locations in the hardware contract.

    Parameters
    ----------
    neuron : EquationNeuron
        Model before or after intrinsic lowering.

    Yields
    ------
    tuple of str
        Location and expression, including exponential-Euler Jacobians and events.
    """
    for variable, expression in neuron.equations.items():
        yield f"equation {variable}", expression
    if neuron.method == "exp_euler":
        for variable, expression in neuron.jacobian_expressions.items():
            yield f"jacobian {variable}", expression
    if neuron.threshold_expr:
        yield "threshold", neuron.threshold_expr
    for variable, expression in neuron.reset_rules.items():
        yield f"reset {variable}", expression
    if neuron.rate_expression:
        yield "escape rate", neuron.rate_expression
    if neuron.probability_expression:
        yield "spike probability", neuron.probability_expression
    if neuron.spike_value_expr:
        yield "spike value", neuron.spike_value_expr


def _check_divisors(
    node: ast.expr,
    where: str,
    q: Q88,
    fixed: dict[str, float],
    changing: frozenset[str],
) -> None:
    """Reject a proven zero in the emitted wide divide before generating source."""
    for part in ast.walk(node):
        if not isinstance(part, ast.BinOp) or not isinstance(part.op, ast.Div):
            continue
        divisor = part.right
        if isinstance(divisor, ast.Constant):
            # A source literal becomes a reciprocal multiply. Even if the
            # literal rounds to zero, its reciprocal may be representable.
            if divisor.value != 0:
                continue
        elif native_denominator_range(divisor, q, fixed, changing) != (0, 0):
            continue
        raise AuthoredRefusal(
            f"{where}: divisor {ast.unparse(divisor)!r} encodes zero in "
            f"Q{q.data_width - q.fraction}.{q.fraction}; "
            "use a nonzero divisor or a format that preserves it"
        )


def prepare_neuron(
    neuron: EquationNeuron, *, q: Q88 | None = None, param_ports: tuple[str, ...] = ()
) -> EquationNeuron:
    """Check authored bindings, then lower held state, noise and Philox thresholds.

    Parameters
    ----------
    neuron : EquationNeuron
        Original model supplied to a compiler entry point.
    q : Q88 or None, optional
        Direct emission format. Analysis clients omit it to inspect unsafe
        expressions. Native IR performs its own branch-sensitive proof.
    param_ports : tuple of str, optional
        Parameters supplied through live folded datapath ports.

    Returns
    -------
    EquationNeuron
        Lowered compiler input, including held-state transitions; the original
        model is preserved by each transform.

    Raises
    ------
    ValueError
        If an authored call names a numeric binding.
    AuthoredRefusal
        If a divisor is proven to encode zero in the requested emission format.

    Notes
    -----
    Internal calls introduced afterward, such as ``randn`` for ``xi`` and
    ``exprel`` for exponential Euler, are independent of numeric model bindings.
    """
    bound = {*neuron.equations, *neuron.initial_state, *neuron.parameters, *neuron.constants}
    fixed = {**neuron.parameters, **neuron.constants}
    changing = frozenset({"I", *neuron.initial_state, *neuron.equations, *param_ports})
    for where, expression in equation_expressions(neuron):
        node = ast.parse(expression, mode="eval")
        check_call_bindings(node, bound)
        if q is not None and "/" in expression:
            _check_divisors(node.body, where, q, fixed, changing)
    return lower_held_state(lower_philox_threshold(lower_diffusion_noise(neuron)))
