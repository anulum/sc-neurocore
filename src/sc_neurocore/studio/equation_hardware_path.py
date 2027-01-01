# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — One-command hardware path for authored equations

"""Compile and qualify an ordered authored equation model through synthesis."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

from sc_neurocore.compiler.hardware_numeric_contract import (
    HardwareNumericContract,
    hardware_numeric_contract,
)
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.compiler.verilog_compiler import compile_to_verilog
from sc_neurocore.hdl_gen import sanitize_ident
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.studio.compile_traceability import JsonValue, StudioCompileTraceability
from sc_neurocore.studio.compile_work_bound import refuse_compile_work_over_bound
from sc_neurocore.studio.equation_ir import equation_model
from sc_neurocore.studio.equation_ir_schema import AuthoredEquationModel
from sc_neurocore.studio.hardware_path import (
    DEFAULT_CURRENT,
    DEFAULT_N_STEPS,
    DEFAULT_TARGET,
    PLACE_AND_ROUTE_TARGETS,
    HardwarePathRefusal,
    HardwarePathResult,
    _accept_output,
    _Recorder,
    _synthesis_only_stage,
    _terminal_stage,
    _write_cosim,
    require_bit_exact,
)
from sc_neurocore.studio.model_cosim import run_equation_cosim
from sc_neurocore.studio.synthesis import check_tools
from sc_neurocore.studio.synthesis_profiles import _TARGETS


def run_equation_hardware_path(
    model: AuthoredEquationModel,
    *,
    out_dir: Path,
    q_format: str = "Q8.8",
    current: float = DEFAULT_CURRENT,
    n_steps: int = DEFAULT_N_STEPS,
    target: str = DEFAULT_TARGET,
    module_name: str = "sc_equation_neuron",
) -> HardwarePathResult:
    """Compile an authored model, verify its fixed-point trace and synthesise its RTL.

    Parameters
    ----------
    model : AuthoredEquationModel
        Ordered equation, state, parameter, timing and event declarations.
    out_dir : Path
        New or empty directory for the hardware-path manifest and artefacts.
    q_format : str, default="Q8.8"
        Signed fixed-point format with 8, 16 or 32 total bits.
    current : float, default=DEFAULT_CURRENT
        Constant drive before the mandatory stress schedule.
    n_steps : int, default=DEFAULT_N_STEPS
        Number of constant-drive cycles, from 1 to 2048.
    target : str, default=DEFAULT_TARGET
        Studio synthesis target. Route where the relevant nextpnr is available.
    module_name : str, default="sc_equation_neuron"
        Unescaped Verilog top-level name.

    Returns
    -------
    HardwarePathResult
        Digest-bound request, RTL, parity, guarantee and tool evidence.

    Raises
    ------
    HardwarePathRefusal
        The input or a hardware-path stage is unsupported or failed.
    """
    out_dir = Path(out_dir)
    _accept_output(out_dir)
    if not math.isfinite(current):
        raise HardwarePathRefusal(
            "configuration", "configuration-refused", "Current must be finite."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    request = {
        "model": module_name,
        "source": "authored-equation",
        "equation_model": model.model_dump(mode="json"),
        "q_format": q_format,
        "current": current,
        "n_steps": n_steps,
        "target": target,
    }
    recorder = _Recorder(out_dir, request)
    boundary: dict[str, list[str]] = {"establishes": [], "does_not_establish": []}
    try:
        _run_equation_stages(recorder, boundary, model, q_format, current, n_steps, target)
    except HardwarePathRefusal as refusal:
        boundary["does_not_establish"].append(f"any result after the refused {refusal.stage} stage")
        refusal.manifest_path, _, _ = recorder.finish(refusal=refusal, boundary=boundary)
        raise
    manifest, summary, details = recorder.finish(refusal=None, boundary=boundary)
    return HardwarePathResult(out_dir, manifest, summary, details)


def _run_equation_stages(
    recorder: _Recorder,
    boundary: dict[str, list[str]],
    model: AuthoredEquationModel,
    q_format: str,
    current: float,
    n_steps: int,
    target: str,
) -> None:
    """Complete each admitted stage before exposing the RTL to the next."""
    profile = _TARGETS.get(target)
    if profile is None:
        raise HardwarePathRefusal(
            "capabilities",
            "unknown-target",
            f"Unknown target {target!r}. Choose {', '.join(_TARGETS)}.",
        )
    tools = check_tools()
    recorder.tools["eda"] = {name: entry.get("version") for name, entry in tools.items()}
    if not tools["yosys"]["available"]:
        raise HardwarePathRefusal("capabilities", "synthesise-refused", "Yosys is unavailable.")
    recorder.stage("capabilities", target=target)

    verilog, traceability, report = _verify_equation(recorder, model, q_format, current, n_steps)
    _record_guarantees(recorder, boundary, report)
    if target in PLACE_AND_ROUTE_TARGETS and tools[f"nextpnr_{target}"]["available"]:
        _terminal_stage(recorder, boundary, verilog, target, traceability, report)
    else:
        pnr_reason = (
            f"nextpnr for {target} is unavailable"
            if profile.get("pnr") is not None
            else f"the toolchain has no routing terminal for {target}"
        )
        _synthesis_only_stage(recorder, boundary, verilog, target, tools, pnr_reason, report)
    boundary["does_not_establish"].append("physical board behaviour, power, timing or resources")


def _verify_equation(
    recorder: _Recorder,
    model: AuthoredEquationModel,
    q_format: str,
    current: float,
    n_steps: int,
) -> tuple[str, Mapping[str, object], Mapping[str, object]]:
    """Emit the exact RTL and require agreement before yielding it to synthesis."""
    module = recorder.model
    neuron, fmt, numeric, verilog = _compile_equation(model, module, q_format)
    source_payload: dict[str, JsonValue] = {
        "model_name": module,
        "model": model.model_dump(mode="json"),
        "q_format": fmt.q_label,
    }
    traceability = StudioCompileTraceability(
        equations=(),
        threshold=None,
        reset=None,
        params={},
        init={},
        module_name=module,
        verilog=verilog,
        source="authored-equation",
        source_payload_override=source_payload,
    ).to_public_dict()
    configuration = {
        "source": "authored-equation",
        "compile_input_sha256": traceability["input_sha256"],
        "integrator": neuron.method,
        "q_format": fmt.q_label,
        "numeric_contract": numeric.to_public_dict(),
    }
    relative = f"rtl/{module}.v"
    digest = recorder.write(relative, verilog.encode("utf-8"))
    recorder.write_json("rtl/compile_traceability.json", traceability)
    recorder.write_json("rtl/configuration.json", configuration)
    recorder.stage("configuration", rtl=relative, rtl_sha256=digest, module_name=module)
    try:
        execution = run_equation_cosim(
            neuron,
            lambda: verilog,
            q_format=fmt,
            module_name=module,
            configuration=configuration,
            current=current,
            n_steps=n_steps,
        )
    except ValueError as error:
        raise HardwarePathRefusal("cosimulation", "cosim-refused", str(error)) from None
    except RuntimeError as error:
        raise HardwarePathRefusal("cosimulation", "cosim-failed", str(error)) from None
    recorder.tools["cosimulation"] = execution.report["tools"]
    _write_cosim(recorder, execution)
    recorder.write_json("cosim/reference_trace.json", execution.reference_trace)
    recorder.write_json("cosim/rtl_trace.json", execution.rtl_trace)
    recorder.write_json("cosim/stress_reference_trace.json", execution.stress_reference_trace)
    recorder.write_json("cosim/stress_rtl_trace.json", execution.stress_rtl_trace)
    report = require_bit_exact(execution.report, model_name=module)
    recorder.stage("cosimulation", bit_exact=True, report="cosim/report.json")
    return verilog, traceability, report


def _compile_equation(
    model: AuthoredEquationModel, module_name: str, q_format: str
) -> tuple[EquationNeuron, QFormat, HardwareNumericContract, str]:
    """Validate the source and require an exact C mirror for its numerical contract."""
    expressions = [item.expression for item in (*model.equations, *model.reset)]
    expressions.extend(
        expression
        for expression in (model.rate_expression, model.probability_expression, model.spike_value)
        if expression is not None
    )
    try:
        refuse_compile_work_over_bound(expressions, model.threshold, None)
        module = sanitize_ident(module_name, "module name")
        fmt = QFormat.from_string(q_format)
        if fmt.total_bits not in {8, 16, 32} or not 0 <= fmt.fraction_bits < fmt.total_bits:
            raise ValueError("The equation path requires a signed 8, 16 or 32-bit Q-format.")
        neuron = equation_model(model)
        numeric = hardware_numeric_contract(neuron, fmt)
        if not numeric.representable:
            raise ValueError(numeric.refusal())
        if numeric.arithmetic is None:
            raise ValueError(numeric.mirror_refusal)
        verilog = compile_to_verilog(neuron, module, fmt.total_bits, fmt.fraction_bits)
    except (ValueError, NotImplementedError) as error:
        raise HardwarePathRefusal("configuration", "configuration-refused", str(error)) from None
    return neuron, fmt, numeric, verilog


def _record_guarantees(
    recorder: _Recorder, boundary: dict[str, list[str]], report: Mapping[str, object]
) -> None:
    """Write the actual parity guarantee and its limited scope."""
    statement = "Bit-exact C and RTL state and event words for the requested and stress schedules."
    limit = "Formal properties and floating-point fidelity are outside this comparison."
    recorder.write_json(
        "guarantees.json",
        {
            "schema_version": "sc-neurocore.studio.equation-guarantee-summary.v1",
            "classification": "CO-SIMULATED ONLY",
            "report": "cosim/report.json",
            "sample_count": report["sample_count"],
            "statement": statement,
            "limits": [limit],
        },
    )
    recorder.write("guarantees.txt", f"CO-SIMULATED ONLY\n{statement}\n{limit}\n".encode())
    recorder.stage("guarantees", report="guarantees.json")
    boundary["establishes"].append(statement)
    boundary["does_not_establish"].append(limit)
