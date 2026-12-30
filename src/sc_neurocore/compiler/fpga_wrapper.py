# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — FPGA compilation wrapper

"""High-level wrapper for ODE to FPGA RTL compilation."""

from __future__ import annotations

from typing import Any

from ..neurons.equation_builder import EquationNeuron
from .rtl_refusals import RtlCompileRefusal
from .verilog_compiler import compile_to_verilog


def equation_to_fpga(
    *equation_strings: str,
    threshold: str | None = None,
    reset: str | None = None,
    params: dict[str, Any] | None = None,
    init: dict[str, Any] | None = None,
    constants: dict[str, Any] | None = None,
    dt: Any = 0.1,
    module_name: str = "sc_equation_neuron",
    data_width: int = 16,
    fraction: int = 8,
    units: str = "none",
    input_unit: Any | None = None,
    function_lowering: str = "v2",
    detection: str = "level",
) -> tuple[EquationNeuron, str]:
    """Build an Euler neuron and emit its registered fixed-point Verilog.

    Parameters
    ----------
    *equation_strings : str
        Differential equations supplied separately or separated by semicolons.
    threshold, reset : str, optional
        Spike condition and state assignments on a spike.
    params, init, constants : dict, optional
        Model parameters, initial state and named constants.
    dt : float or quantity, optional
        Euler timestep in the model's units.
    module_name : str, optional
        Name of the generated Verilog module.
    data_width, fraction : int, optional
        Signed word width and fractional bits. The default is Q8.8.
    units : str, optional
        Use "strict" to validate physical dimensions.
    input_unit : quantity, optional
        Unit of the external input in strict mode.
    function_lowering : str, optional
        Use "v2" (default) for structured function units or "lut-v1" for the
        smaller, less exact fixed tables. Python evaluation is unchanged.
    detection : str, optional
        When the condition counts as a spike. "level" (default) counts every
        step on which it holds; "crossing" counts only a step on which it
        holds and did not hold before. The two differ for a model without a
        reset, and there the module follows the same rule as the neuron.

    Returns
    -------
    tuple of EquationNeuron and str
        The Python model and the generated Verilog source.

    Raises
    ------
    RtlCompileRefusal
        No text holds an equation, so the module would compute nothing.
    """
    from ..neurons.equation_builder import from_equations

    expanded: list[str] = []
    for s in equation_strings:
        expanded.extend(part.strip() for part in s.split(";") if part.strip())
    if not expanded:
        raise RtlCompileRefusal("at least one equation is required")

    neuron = from_equations(
        *expanded,
        threshold=threshold,
        reset=reset,
        params=params,
        init=init,
        constants=constants,
        dt=dt,
        units=units,
        input_unit=input_unit,
        detection=detection,
    )
    verilog = compile_to_verilog(
        neuron,
        module_name=module_name,
        data_width=data_width,
        fraction=fraction,
        function_lowering=function_lowering,
    )
    return neuron, verilog
