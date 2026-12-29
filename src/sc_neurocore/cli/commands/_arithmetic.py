# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Arithmetic reports for the equation command

"""Check arithmetic before the CLI writes any RTL or companion files."""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction

from sc_neurocore.compiler.arithmetic_analysis import ArithmeticAnalysis, analyze_arithmetic
from sc_neurocore.compiler.hardware_numeric_contract import EncodedQuantity
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron


Ranges = dict[str, tuple[Fraction, Fraction]]


def _ranges(values: list[str]) -> Ranges:
    """Parse the inclusive input bounds without converting decimal text to binary floats."""
    result: Ranges = {}
    for spec in values:
        name, _, interval = spec.partition("=")
        name = name.strip()
        if name in result:
            raise ValueError(f"duplicate --arithmetic-range for {name!r}")
        try:
            low, high = interval.split(":")
            result[name] = (Fraction(low), Fraction(high))
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError(f"--arithmetic-range expects NAME=LOW:HIGH, got {spec!r}") from exc
    return result


def _telemetry(bounds: Ranges, width: int, fraction: int, external_fraction: int) -> Ranges:
    """Align the adaptive drive from the external word before checking the LP equation."""
    if "I" not in bounds:
        return bounds
    low, high = bounds["I"]
    rail = 1 << (width - 1)

    def convert(value: Fraction) -> Fraction:
        """Match the wrapper's signed shift followed by telemetry saturation."""
        external = round(value * (1 << external_fraction))
        scaled = (external << fraction) >> external_fraction
        return Fraction(min(rail - 1, max(-rail, scaled)), 1 << fraction)

    return {**bounds, "I": (convert(low), convert(high))}


def _operand_changes(
    neuron: EquationNeuron, report: ArithmeticAnalysis, ports: list[str]
) -> list[EncodedQuantity]:
    """Retain distinct stored values changed by quantisation, outside the fit verdict."""
    from sc_neurocore.compiler.equation_lowering import prepare_neuron
    from sc_neurocore.compiler.hardware_numeric_contract import _deduplicated, _source_quantities

    items = _source_quantities(
        prepare_neuron(neuron),
        authored=neuron,
        data_width=report.data_width,
        fraction=report.fraction,
    )
    return [
        item
        for item in _deduplicated(items)
        if item.status in {"rounded", "underflows_to_zero"}
        and not (item.kind in {"parameter", "constant"} and item.name in ports)
    ]


def _diagnostic(label: str, report: ArithmeticAnalysis) -> str:
    """Separate reset evidence, possible loss and an unresolved obligation."""
    domain = "zero drive at reset" if report.scope == "reset" else "declared input ranges"
    severity = "Arithmetic" if report.verdict == "proven_fit" else "Warning"
    text = f"{severity}: {label}, {domain}: {report.verdict}."
    if report.unknown:
        text += " " + " / ".join(report.unknown)
    losses = report.witnessed_losses or report.losses
    if losses:
        text += " " + losses[0].describe()
        if len(losses) > 1:
            text += f" {sum(item.occurrences for item in losses[1:])} more conversions."
        if report.wider_bits is not None:
            text += (
                f" A {report.wider_bits}-bit word with {report.fraction} fractional bits"
                " fits this transition on the same input codes."
            )
        elif not report.unknown:
            text += " No supported wider word was proved to fit at this fractional precision."
    return text


def check_arithmetic(
    args: argparse.Namespace,
    neuron: EquationNeuron,
    param_ports: list[str],
    formats: list[tuple[str, int, int]],
    pipelined: bool,
) -> None:
    """Warn on a concrete reset failure or check explicit ranges before compilation.

    Parameters
    ----------
    args : argparse.Namespace
        Parsed equation compiler arguments.
    neuron : EquationNeuron
        Model after the source operand checks.
    param_ports : list[str]
        Names carried by live inputs.
    formats : list[tuple[str, int, int]]
        Datapath labels, word widths and fractional widths in telemetry order.
    pipelined : bool
        Whether product registers may hold earlier input words.

    Raises
    ------
    ValueError
        A requested domain is invalid or strict mode lacks a proof.
    """
    bounds = _ranges(args.arithmetic_range)
    explicit = bool(bounds or args.require_arithmetic_fit or args.arithmetic_report)
    reports: list[tuple[str, ArithmeticAnalysis]] = []
    for label, bits, frac in formats:
        if not explicit and (bits > 64 or bits == frac):
            continue
        domain = _telemetry(bounds, bits, frac, formats[-1][2]) if label == "LP " else bounds
        fmt = QFormat(bits - frac, frac)
        report = analyze_arithmetic(
            neuron,
            fmt,
            bounds=domain,
            from_reset=not explicit,
            pipelined=pipelined,
            param_ports=param_ports,
            function_lowering=args.function_lowering,
            random_precision=args.random_precision,
        )
        reports.append((label + fmt.q_label, report))
    for label, report in reports:
        _show_report(args, neuron, param_ports, label, report)
    if args.require_arithmetic_fit:
        for label, report in reports:
            try:
                report.require_fit()
            except ValueError as exc:
                raise ValueError(f"{label} {exc}") from exc


def _show_report(
    args: argparse.Namespace,
    neuron: EquationNeuron,
    ports: list[str],
    label: str,
    report: ArithmeticAnalysis,
) -> None:
    """Show coefficient error independently of the result of the overflow proof."""
    changed = _operand_changes(neuron, report, ports)
    if args.arithmetic_report:
        data = {
            "datapath": label,
            **report.to_public_dict(),
            "rounded_operands": [item.to_public_dict() for item in changed],
        }
        print(json.dumps(data, allow_nan=False), file=sys.stderr)
        return
    if args.arithmetic_range or args.require_arithmetic_fit or report.witnessed_losses:
        print(_diagnostic(label, report), file=sys.stderr)
    for item in changed:
        error = item.relative_error
        assert error is not None
        print(f"  {label} {item.describe()} ({error:.5%} relative error)")
