# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Precision checks and RTL emission for the equation command

"""Load the equation builder and compiler only when compiling an equation."""

from __future__ import annotations

import argparse
import re

from sc_neurocore.neurons.equation_builder import EquationNeuron


def _datapath_formats(args: argparse.Namespace) -> list[tuple[str, int, int]]:
    """Return the label, the word width and the fraction of each datapath; the last is external."""
    from sc_neurocore.compiler.validation import _coerce_precision

    if not args.adaptive_precision:
        return [("", args.data_width, args.fraction)]
    formats = []
    for tag, precision, width, fraction in (
        ("lp", args.lp_precision, args.lp_width, args.lp_frac),
        ("hp", args.hp_precision, args.hp_width, args.hp_frac),
    ):
        bits, frac, *_ = _coerce_precision(
            precision, default_width=width, default_frac=fraction, tag=tag
        )
        formats.append((tag.upper() + " ", bits, frac))
    return formats


def checked_format(
    args: argparse.Namespace, neuron: EquationNeuron, param_ports: list[str]
) -> tuple[int, int]:
    """Validate the signed operands of each datapath before generating any files.

    Parameters
    ----------
    args : argparse.Namespace
        Precision, lowering and adaptive mode requested on the command line.
    neuron : EquationNeuron
        Model built from the supplied equations.
    param_ports : list[str]
        Parameters supplied through input ports.

    Returns
    -------
    tuple[int, int]
        Word width and fractional width of the external interface.

    Raises
    ------
    ValueError
        A port, format or encoded operand is invalid for a selected datapath.
    """
    from sc_neurocore.compiler.equation_lowering import prepare_neuron
    from sc_neurocore.compiler.hardware_numeric_contract import _operand_format_hint, _quantities
    from sc_neurocore.compiler.neuron_ports import checked_param_ports

    formats = _datapath_formats(args)
    # Use only the encoding pass. Generating kernels and measuring function
    # approximation errors is unnecessary for checking the input words.
    live = checked_param_ports(neuron, param_ports)
    lowered = prepare_neuron(neuron)
    for label, bits, frac in formats:
        if bits < 1 or not 0 <= frac <= bits:
            raise ValueError("Expected a positive data width and 0 <= fraction <= data width")
        for quantity in _quantities(
            lowered,
            authored=neuron,
            data_width=bits,
            fraction=frac,
            rounding="truncate",
            function_lowering=args.function_lowering,
            param_ports=live,
        ):
            if quantity.blocking:
                message = f"{label}Q{bits - frac}.{frac}: {quantity.describe()}"
                if quantity.kind != "divisor":
                    message += ". " + _operand_format_hint(
                        lowered, authored=neuron, data_width=bits, fraction=frac
                    )
                raise ValueError(message)
    return formats[-1][1:]


def function_error_lines(args: argparse.Namespace, neuron: EquationNeuron) -> list[str]:
    """Say how far the functions of the circuit are from the exact ones.

    A model that fires in the simulation can stay silent in a circuit whose tables are too
    coarse for it, and nothing in the generated file shows that.

    Parameters
    ----------
    args : argparse.Namespace
        Precision, lowering and adaptive mode requested on the command line.
    neuron : EquationNeuron
        Model whose operands fit the requested formats.

    Returns
    -------
    list[str]
        One line for each function call and datapath with the largest error that the
        measurement found, in units of the model and in LSB of the format. The line says how
        many values were tried where that is not every value that the argument can take.
        Advice follows when a fixed table is off by more than one LSB. A model without
        functions gives no line.
    """
    from sc_neurocore.compiler.function_call_domains import function_call_contracts

    lines: dict[str, None] = {}
    coarse = False
    for label, bits, frac in _datapath_formats(args):
        for call in function_call_contracts(
            neuron, bits, frac, function_lowering=args.function_lowering
        ):
            line, measured = f"  {label}{call.location}: {call.expression}: ", call.accuracy
            if measured is None or measured.max_error is None:
                reason = call.refusal or "its argument is never where the function is defined"
                lines[f"{line}error unknown, {reason}"] = None
                continue
            steps = measured.max_error * 2.0**frac
            place = ", ".join(f"{value:.6g}" for value in measured.worst_inputs)
            line += f"largest error {measured.max_error:.3g} ({steps:.3g} LSB) at {place}"
            if not measured.exhaustive:
                line += (
                    f", {measured.codes_evaluated} of {measured.domain_cardinality} values tried"
                )
            lines[line] = None
            coarse = coarse or steps > 1
    if coarse and args.function_lowering == "lut-v1":
        lines["  Fixed tables (lut-v1). --function-lowering v2 computes these functions"] = None
        lines["  more closely; compare the spikes of both circuits with your model."] = None
    return list(lines)


def pipeline_latency(verilog: str) -> int:
    """Read the number of product registers present in the emitted circuit.

    Parameters
    ----------
    verilog : str
        Module emitted by the equation compiler.

    Returns
    -------
    int
        The latency exposed by the module, or zero when no product was registered.
    """
    latency = re.search(r"^assign latency = \d+'d(\d+);$", verilog, re.MULTILINE)
    return int(latency[1]) if latency else 0


def compile_rtl(
    args: argparse.Namespace,
    neuron: EquationNeuron,
    param_ports: list[str],
    pipeline_stages: int,
    pipeline_points_list: list[str] | None,
) -> str | None:
    """Resolve automatic pipeline stages and emit the selected hardware.

    Parameters
    ----------
    args : argparse.Namespace
        Command line options for the hardware target.
    neuron : EquationNeuron
        Model whose operands fit the requested formats.
    param_ports : list[str]
        Parameters to expose as input ports in the fixed datapath.
    pipeline_stages : int
        Requested number of register stages, or minus one for automatic selection.
    pipeline_points_list : list[str] | None
        Optional names of intermediate values at which to insert registers.

    Returns
    -------
    str | None
        Generated Verilog, or None for an incompatible adaptive pipeline request.
    """
    from sc_neurocore.compiler.equation_compiler import compile_to_verilog

    # Auto pipeline: compute from ODE critical path
    if pipeline_stages == -1:
        from sc_neurocore.compiler.static_analysis import (
            critical_path_depth,
            pipeline_stages_needed,
        )

        max_depth = max(
            (critical_path_depth(expr) for expr in neuron.equations.values()), default=0
        )
        # Default Artix-7 100 MHz — use profile if available
        freq = 100
        pipeline_stages = pipeline_stages_needed(max_depth, freq)
        print(f"  Auto-pipeline: depth={max_depth}, stages={pipeline_stages}")

    if getattr(args, "adaptive_precision", False):
        from sc_neurocore.compiler.adaptive_runtime_precision import (
            compile_adaptive_precision,
        )

        if pipeline_stages != 0 or pipeline_points_list:
            # The wrapper times its LP/HP datapaths as single-cycle modules.
            print("Error: --adaptive-precision does not support --pipeline/--pipeline-points")
            return None

        verilog = compile_adaptive_precision(
            neuron,
            module_name=args.module_name,
            lp_width=args.lp_width,
            lp_frac=args.lp_frac,
            hp_width=args.hp_width,
            hp_frac=args.hp_frac,
            lp_precision=getattr(args, "lp_precision", None),
            hp_precision=getattr(args, "hp_precision", None),
            function_lowering=args.function_lowering,
            random_precision=args.random_precision,
        )
    else:
        verilog = compile_to_verilog(
            neuron,
            module_name=args.module_name,
            data_width=args.data_width,
            fraction=args.fraction,
            pipeline_stages=pipeline_stages,
            pipeline_points=pipeline_points_list,
            function_lowering=args.function_lowering,
            random_precision=args.random_precision,
            control_ports=args.control_ports,
            param_ports=param_ports,
        )
    from ._arithmetic import check_arithmetic

    try:
        check_arithmetic(
            args,
            neuron,
            param_ports,
            _datapath_formats(args),
            pipeline_latency(verilog) > 0,
        )
    except ValueError as exc:
        print(f"Error: equation format: {exc}")
        return None
    return verilog
