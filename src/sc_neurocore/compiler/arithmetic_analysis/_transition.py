# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Integration and event boundaries in equation arithmetic

"""Enclose one complete enabled transition in the generated equation datapath."""

from __future__ import annotations

import ast
from dataclasses import dataclass

from ...neurons.equation_builder import EquationNeuron
from ..fixed_expression_ranges import Bounds
from ._expressions import Expressions
from ._predicates import Environment, join, partition
from ._words import Trace, add


def _parse(text: str) -> ast.expr:
    """Preserve the original source offsets of each field."""
    return ast.parse(text, mode="eval").body


@dataclass(frozen=True, slots=True)
class Transition:
    """Evaluate derivatives, state commits and simultaneous event assignments."""

    neuron: EquationNeuron
    trace: Trace
    equations: dict[str, ast.expr]
    jacobians: dict[str, ast.expr]

    def integrate(self, env: Environment) -> Environment:
        """Apply simultaneous maps or the selected numerical integrator."""
        method = self.neuron.method
        if method == "rk4":
            return self._rk4(env)
        state = env.copy()
        result: Environment = {}
        for name, node in self.equations.items():
            expr = Expressions(self.trace, f"equation {name}", method)
            site = expr.site(node)
            value = expr.wide(node, state)
            if method != "map":
                site = Expressions(self.trace, expr.location, f"{method} time step").site(node)
                value = site.multiply(value, self.trace.constant(self.neuron.dt))
                if method == "exp_euler":
                    site = Expressions(self.trace, expr.location, "exp_euler correction").site(node)
                    value = site.multiply(value, self._factor(name, state))
                site = Expressions(self.trace, expr.location, f"{method} accumulation").site(node)
                value = add(env[name], value)
            result[name] = site.commit(value)
            if method == "gauss_seidel":
                state[name] = result[name]
        return result

    def _factor(self, name: str, env: Environment) -> Bounds:
        """Use the symbolic diagonal derivative and the actual exprel implementation."""
        expr = Expressions(self.trace, f"jacobian {name}", "exp_euler")
        jacobian = self.jacobians[name]
        argument = expr.site(jacobian).multiply(
            expr.wide(jacobian, env), self.trace.constant(self.neuron.dt)
        )
        return expr.unit("exprel", [argument])

    def _rk4(self, env: Environment) -> Environment:
        """Narrow RK4 derivatives and stage advances before the final weighted sum."""
        width, dt = self.trace.q.data_width, self.neuron.dt
        stage = env.copy()
        weighted = {name: (0, 0) for name in self.equations}
        for index, scale in enumerate((dt / 2, dt / 2, dt, None), 1):
            advanced = env.copy()
            for name, node in self.equations.items():
                expr = Expressions(self.trace, f"equation {name}", f"rk4 k{index}")
                value = expr.value(node, stage, width)
                term = add(value, value) if index in (2, 3) else value
                weighted[name] = add(weighted[name], term)
                if scale is not None:
                    site = Expressions(self.trace, expr.location, f"rk4 k{index} advance").site(
                        node
                    )
                    delta = site.multiply(value, self.trace.constant(scale))
                    advanced[name] = site.narrow(add(env[name], delta), width, "stage advance")
            stage = advanced
        result: Environment = {}
        for name, node in self.equations.items():
            site = Expressions(self.trace, f"equation {name}", "rk4 accumulation").site(node)
            delta = site.multiply(weighted[name], self.trace.constant(dt / 6), extra=3)
            result[name] = site.commit(add(env[name], delta))
        return result

    def events(self, env: Environment, *, reset: bool) -> Environment:
        """Apply simultaneous resets and the graded output on firing paths only."""
        neuron = self.neuron
        expr = Expressions(self.trace, "threshold", "decision")
        if not neuron.threshold_expr:
            return {name: env[name] for name in self.equations}
        yes, no = partition(_parse(neuron.threshold_expr), env, expr.wide, self.trace)
        if neuron._edge_detection:
            if reset and neuron.initial_threshold_active():
                yes, no = None, env
            elif not reset:
                self.trace.history_start = len(self.trace.losses)
                no = env
        if yes is not None:
            fired = yes.copy()
            for name, text in neuron.reset_rules.items():
                fired[name] = self._event_value(f"reset {name}", text, yes)
            if neuron.spike_value_expr:
                self._event_value("spike value", neuron.spike_value_expr, yes)
            no = join(no, fired)
        assert no is not None
        return {name: no[name] for name in self.equations}

    def _event_value(self, location: str, text: str, env: Environment) -> Bounds:
        """Narrow a graded output or reset using the final word policy."""
        expr = Expressions(self.trace, location, "event")
        node = _parse(text)
        return expr.site(node).commit(expr.wide(node, env))


def step(neuron: EquationNeuron, inputs: Environment, trace: Trace, *, reset: bool) -> Environment:
    """Follow substeps and evaluate the event once at the macro boundary.

    Stochastic draws require additional input histories. Limit the number of
    expressions unrolled in an interactive report. Neither case can establish
    fit or a concrete failure on the deterministic input words alone.
    """
    if neuron.uses_random_draws or neuron._stochastic_threshold_enabled:
        trace.unknown.add("stochastic arithmetic requires a random input history")
    if neuron.substeps * len(neuron.equations) > 65536:
        trace.unknown.add("more than 65536 state updates in one transition")
    if trace.unknown:
        return {name: trace.word for name in neuron.equations}
    transition = Transition(
        neuron,
        trace,
        {name: _parse(text) for name, text in neuron.equations.items()},
        {name: _parse(text) for name, text in neuron.jacobian_expressions.items()},
    )
    fixed = {**neuron.parameters, **neuron.constants}
    env = {name: trace.constant(value) for name, value in fixed.items()}
    env.update(inputs)
    previous = {f"{name}_prev": inputs[name] for name in neuron.equations}
    for trace.substep in range(1, neuron.substeps + 1):
        env.update(transition.integrate(env))
    return transition.events({**env, **previous}, reset=reset)
