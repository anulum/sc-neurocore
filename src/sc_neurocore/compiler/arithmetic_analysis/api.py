# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Public analysis of compiled fixed-point arithmetic

"""Check a declared code domain in one equation or verified graph transition."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from fractions import Fraction

from ...neurons.equation_builder import EquationNeuron
from ..equation_lowering import prepare_neuron
from ..fixed_expression_ranges import Bounds
from ..neuron_ports import checked_param_ports
from ..q_format import QFormat
from ..verilog_compiler_config import Q88
from ._predicates import Environment
from ._transition import step
from ._words import Trace, limits
from .report import ArithmeticAnalysis

Endpoint = float | Fraction
InputBounds = Mapping[str, tuple[Endpoint, Endpoint]]


def _encode(name: str, interval: tuple[Endpoint, Endpoint], q: Q88) -> Bounds:
    """Check the supplied real endpoints before rounding them to signed codes."""
    low, high = interval
    if (
        any(
            type(v) not in (int, float, Fraction) or (isinstance(v, float) and not math.isfinite(v))
            for v in interval
        )
        or low > high
    ):
        raise ValueError(f"{name} needs ordered finite real endpoints")
    lo, hi = limits(q.data_width)
    scale = 1 << q.fraction
    if Fraction(low) * scale < lo or Fraction(high) * scale > hi:
        raise ValueError(f"{name} endpoints are outside the signed input word")
    return round(Fraction(low) * scale), round(Fraction(high) * scale)


def _inputs(
    neuron: EquationNeuron, q: Q88, ports: tuple[str, ...], bounds: InputBounds, reset: bool
) -> tuple[Environment, Environment]:
    """Return the admitted code box and a concrete point in the same box."""
    fixed = {**neuron.parameters, **neuron.constants}
    values = {**neuron.initial_state, "I": 0.0, **{name: fixed[name] for name in ports}}
    for name in bounds:
        if name not in values:
            raise ValueError(f"{name!r} is not a state, I or a declared parameter port")
    if reset and bounds:
        raise ValueError("the zero-drive reset check cannot take input ranges")
    point = {name: q.exact_code(value) for name, value in values.items()}
    domain: Environment = {}
    trial: Environment = {}
    for name, code in point.items():
        if reset:
            domain[name] = (code, code)
        elif name in bounds:
            domain[name] = _encode(name, bounds[name], q)
        else:
            domain[name] = limits(q.data_width)
        low, high = domain[name]
        sample = min(max(code, low), high)
        trial[name] = (sample, sample)
    return domain, trial


def _wider(
    neuron: EquationNeuron, q: Q88, domain: Environment, ports: tuple[str, ...], reset: bool
) -> int | None:
    """Re-evaluate the original code box and emit a wider registered datapath."""
    from ..verilog_compiler import compile_to_verilog

    for width in (8, 16, 24, 32, 48, 64):
        if width <= q.data_width:
            continue
        candidate = replace(q, data_width=width)
        trace = Trace(candidate)
        try:
            lowered = prepare_neuron(neuron, q=candidate, param_ports=ports)
            step(lowered, domain, trace, reset=reset)
            if trace.unknown or trace.losses:
                continue
            compile_to_verilog(
                neuron,
                data_width=width,
                fraction=q.fraction,
                overflow=q.overflow,
                rounding=q.rounding,
                function_lowering=q.function_lowering,
                random_precision=q.random_precision,
                param_ports=ports,
            )
        except (ValueError, NotImplementedError):
            continue
        return width
    return None


def _analyze(
    neuron: EquationNeuron,
    q: Q88,
    bounds: InputBounds,
    ports: Sequence[str],
    reset: bool,
    pipelined: bool,
) -> ArithmeticAnalysis:
    """Keep possible loss and the concrete trial separate at every confidence level."""
    if not q.signed or not q.fraction < q.data_width <= 64:
        raise ValueError("arithmetic analysis requires a signed word of up to 64 bits")
    if q.overflow not in {"saturate", "wrap", "trap"}:
        raise ValueError(f"unknown overflow policy {q.overflow!r}")
    if q.rounding not in {"truncate", "nearest", "bankers"}:
        raise ValueError(f"unsupported product rounding {q.rounding!r}")
    names = checked_param_ports(neuron, ports)
    q.check_time_step(neuron.dt, neuron.method)
    lowered = prepare_neuron(neuron, q=q, param_ports=names)
    domain, trial = _inputs(lowered, q, names, bounds, reset)
    trace = Trace(q)
    if pipelined:
        trace.unknown.add("registered products require input and pipeline history")
    result = step(lowered, domain, trace, reset=reset)
    sample = trace
    if trace.losses and trial != domain:
        sample = Trace(q)
        step(lowered, trial, sample, reset=reset)
    witnessed = tuple(
        loss
        for loss in sample.losses[: sample.history_start]
        if not sample.unknown and loss.before[0] == loss.before[1]
    )
    return ArithmeticAnalysis(
        data_width=q.data_width,
        fraction=q.fraction,
        scope="reset" if reset else "ranges",
        rounding=q.rounding,
        overflow=q.overflow,
        function_lowering=q.function_lowering,
        param_ports=names,
        inputs=domain,
        next_state=result,
        losses=tuple(trace.losses),
        unknown=tuple(sorted(trace.unknown)),
        witness={key: value[0] for key, value in trial.items()} if witnessed else {},
        witnessed_losses=witnessed,
        wider_bits=_wider(neuron, q, domain, names, reset)
        if trace.losses and not trace.unknown
        else None,
    )


def analyze_arithmetic(
    neuron: EquationNeuron,
    q_format: QFormat,
    *,
    bounds: InputBounds | None = None,
    param_ports: Sequence[str] = (),
    from_reset: bool = False,
    pipelined: bool = False,
    overflow: str = "saturate",
    rounding: str = "truncate",
    function_lowering: str = "lut-v1",
    random_precision: str = "standard",
) -> ArithmeticAnalysis:
    """Check one enabled transition of an equation neuron for signed overflow.

    Parameters
    ----------
    neuron : EquationNeuron
        Model passed to the RTL compiler. Its runtime state is never advanced.
    q_format : QFormat
        Signed state and input format, at most 64 bits.
    bounds : InputBounds | None, default=None
        Inclusive real endpoints for states, drive I or named live ports. Omitted
        inputs cover the entire signed word. Endpoints round to nearest, ties to
        even. Call separately for each box of a disjoint or correlated domain.
    param_ports : Sequence[str], default=()
        Parameters or constants supplied as input words instead of fixed values.
    from_reset : bool, default=False
        Check only the initial states, default parameter values and zero drive.
        This choice excludes explicit bounds.
    pipelined : bool, default=False
        Mark a circuit with delayed products. A single input box cannot prove
        the contents of live pipeline registers, so its verdict is unknown.
    overflow : str, default="saturate"
        Writeback policy of the selected datapath.
    rounding : str, default="truncate"
        Product rounding before word narrowing.
    function_lowering : str, default="lut-v1"
        Use the same lookup tables or structured function units as the circuit.
    random_precision : str, default="standard"
        Precision of the random units. Their input history is outside the proof.

    Returns
    -------
    ArithmeticAnalysis
        Inclusive encoded bounds and exact locations of possible or witnessed
        loss. Call its ``require_fit()`` method to refuse an unproved domain.

    Notes
    -----
    Invalid domains, arithmetic choices and unrepresentable source operands raise ValueError.
    A proof concerns narrowing in one transition. It cannot establish model
    accuracy, the error inside a function unit or a trajectory invariant.
    """
    q = Q88(
        q_format.total_bits,
        q_format.fraction_bits,
        True,
        overflow,
        rounding,
        function_lowering,
        random_precision,
    )
    return _analyze(neuron, q, bounds or {}, param_ports, from_reset, pipelined)


def analyze_ir_arithmetic(
    text: str, *, bounds: InputBounds | None = None, from_reset: bool = False
) -> ArithmeticAnalysis:
    """Verify and replay a source-bound native graph before diagnosing its arithmetic.

    Parameters
    ----------
    text : str
        Native equation IR with its original source payload.
    bounds : InputBounds | None, default=None
        State and drive intervals in model units, as in `analyze_arithmetic`.
    from_reset : bool, default=False
        Restrict the trial to the initial state and zero drive.

    Returns
    -------
    ArithmeticAnalysis
        Report using the verified graph's format, policies and model.

    Notes
    -----
    Requires the native engine. A graph that cannot be reproduced raises ValueError.
    """
    from ..equation_ir_compiler import recompile_ir
    from ..native_equation.replay import restore_source

    replay = recompile_ir(text)
    payload = replay.graph.source_payload
    assert payload is not None
    neuron, q, _, _, _ = restore_source(payload)
    return _analyze(neuron, q, bounds or {}, (), from_reset, replay.pipeline_registers > 0)
