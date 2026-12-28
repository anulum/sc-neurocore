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
from ._fixed_divisor import _FixedValue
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
    tuple[str, str]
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


class EquationOperandError(AuthoredRefusal):
    """Keep the first rejected operand's origin alongside the full diagnostic.

    Parameters
    ----------
    message : str
        Diagnostic shown to the author.
    location : str, default=""
        Source field to highlight, or an empty string when unknown.
    kind : str, default="divisor"
        Operand category for clients that distinguish range and divisor errors.
    """

    def __init__(self, message: str, *, location: str = "", kind: str = "divisor") -> None:
        super().__init__(message)
        self.location = location
        self.kind = kind


class ZeroDivisorError(EquationOperandError):
    """An emitted divide would consume a known zero code."""


class OperandRangeError(EquationOperandError):
    """An authored operand cannot be represented by the selected signed word."""


def _check_words(neuron: EquationNeuron, q: Q88, authored: EquationNeuron) -> None:
    """Enforce the numeric contract on stored operands before emitting any target."""
    # The full report calls the kernel generator. Only its encoding pass is needed here.
    from .hardware_numeric_contract import _operand_format_hint, _source_quantities

    errors: dict[str, tuple[str, str]] = {}
    needed: set[str] = set()
    for item in _source_quantities(
        neuron, authored=authored, data_width=q.data_width, fraction=q.fraction
    ):
        if not item.blocking:
            continue
        if item.kind == "time_step" and item.name == "dt" and neuron.method != "map":
            # Integrators check dt separately. An escape-rate map uses it in the trial.
            continue
        kind = {"modulo_period": "modulo divisor", "literal_divisor": "reciprocal"}.get(
            item.kind, item.kind.replace("_", " ")
        )
        label = (
            f"{item.name} {kind}"
            if item.kind in {"literal", "literal_divisor", "modulo_period"}
            else f"{kind} {item.name}"
        )
        underflow = item.status == "underflows_to_zero"
        needed.add("fractional" if underflow else "integer")
        reason = "rounds to zero in" if underflow else "outside"
        message = (
            f"{label}={item.value!r} {reason} signed Q{q.data_width - q.fraction}.{q.fraction} "
            f"range [{q.min_value!r}, {q.max_value!r}]"
        )
        errors.setdefault(message, (item.name, item.kind))
    if errors:
        location, first_kind = next(iter(errors.values()))
        precision = " and ".join(sorted(needed))
        hint = _operand_format_hint(
            neuron, authored=authored, data_width=q.data_width, fraction=q.fraction
        )
        remedy = f"Use more {precision} bits. {hint}"
        raise OperandRangeError(
            "; ".join(errors) + ". " + remedy, location=location, kind=first_kind
        )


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
        else:
            bounds = native_denominator_range(divisor, q, fixed, changing)
            if bounds is None and any(
                isinstance(op, (ast.Pow, ast.Call)) for op in ast.walk(divisor)
            ):
                # Function calls and powers can lack native bounds. Use the
                # report's exact word only to reject a known zero. A live port
                # still shadows a built-in name, even without a fixed value.
                evaluator = _FixedValue(
                    {name: value for name, value in fixed.items() if name not in changing},
                    bound=frozenset(fixed) | changing,
                    data_width=q.data_width,
                    fraction=q.fraction,
                    rounding=q.rounding,
                    function_lowering=q.function_lowering,
                )
                result = evaluator.evaluate(divisor)
                if result is None or result[0] != 0:
                    continue
            elif bounds != (0, 0):
                continue
        raise ZeroDivisorError(
            f"{where}: divisor {ast.unparse(divisor)!r} encodes zero in "
            f"Q{q.data_width - q.fraction}.{q.fraction}; "
            "use a nonzero divisor or a format that preserves it",
            location=where,
        )


def prepare_neuron(
    neuron: EquationNeuron, *, q: Q88 | None = None, param_ports: tuple[str, ...] = ()
) -> EquationNeuron:
    """Check authored bindings, then lower held state, noise and Philox thresholds.

    Parameters
    ----------
    neuron : EquationNeuron
        Original model supplied to a compiler entry point.
    q : Q88 | None, default=None
        Direct emission format. Analysis clients omit it to inspect unsafe
        expressions. Native IR performs its own branch-sensitive proof.
    param_ports : tuple[str, ...], default=()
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
        If an operand cannot be represented or a divisor encodes zero.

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
    lowered = lower_held_state(lower_philox_threshold(lower_diffusion_noise(neuron)))
    if q is not None:
        _check_words(lowered, q, neuron)
    return lowered
