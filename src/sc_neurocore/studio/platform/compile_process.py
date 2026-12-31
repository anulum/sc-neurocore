# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio compiler process task

"""Importable process task for the Studio compiler endpoint."""

from __future__ import annotations

import json
from collections.abc import Mapping

from sc_neurocore.compiler.equation_compiler import equation_to_fpga
from sc_neurocore.compiler.hardware_numeric_contract import hardware_numeric_contract
from sc_neurocore.compiler.q_format import QFormat
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.compile_traceability import build_compile_traceability
from sc_neurocore.studio.compile_work_bound import refuse_compile_work_over_bound
from sc_neurocore.studio.event_detection import (
    DEFAULT_EVENT_DETECTION,
    EventDetection,
    read_event_detection,
)
from sc_neurocore.studio.platform.action_evidence import (
    write_studio_action_evidence_manifest,
)
from sc_neurocore.studio.platform.jobs import StudioJobContext

_EQUATION_FORMAT = QFormat(8, 8)
COMPILE_PROCESS_TASK = "sc_neurocore.studio.platform.compile_process:run_compile_process_task"


def run_compile_process_task(
    context: StudioJobContext,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Compile one Studio ODE payload in an isolated process.

    Parameters
    ----------
    context : StudioJobContext
        Job sandbox used to write path-confined result and evidence artifacts.
    payload : Mapping[str, object]
        JSON object matching the public ``/api/compile`` request contract.

    Returns
    -------
    dict[str, object]
        Path-free compile response payload.

    Notes
    -----
    Request validation raises ValueError for payloads outside the compile contract.
    """
    request, neuron, verilog = _compile_equations(payload)
    result: dict[str, object] = {
        "chars": len(verilog),
        "numeric_contract": hardware_numeric_contract(neuron, _EQUATION_FORMAT).to_public_dict(),
        "compile_traceability": build_compile_traceability(
            equations=request.equations,
            threshold=request.threshold,
            reset=request.reset,
            params=request.params,
            init=request.init,
            module_name=request.module_name,
            verilog=verilog,
            detection=request.detection,
        ).to_public_dict(),
        "module_name": request.module_name,
        "verilog": verilog,
    }
    result_artifact = context.write_artifact(
        "compiler/result.json",
        _serialize_worker_result(result),
    )
    write_studio_action_evidence_manifest(
        context,
        action_kind="studio.compile",
        result=result,
        result_artifact=result_artifact,
        evidence_artifact_path="compiler/evidence.json",
        evidence_classification="compile",
        replay_route="POST /api/compile",
    )
    return result


def compile_equation_payload(payload: Mapping[str, object]) -> tuple[EquationCompileRequest, str]:
    """Validate a compile payload and compile it to RTL, as the compile task does.

    The task and admission check share the same validation and emission path.
    Only the isolated task computes the additional arithmetic report. The work
    is bounded before the emitter runs, by
    :func:`~sc_neurocore.studio.compile_work_bound.refuse_compile_work_over_bound`.

    Parameters
    ----------
    payload : Mapping[str, object]
        JSON object matching the public ``/api/compile`` request contract.

    Returns
    -------
    tuple[EquationCompileRequest, str]
        The validated request and the RTL compiled from it.

    Notes
    -----
    Validation, parsing or compilation can raise ValueError. The compiler names
    the input that caused an authored refusal.
    """
    request, _, verilog = _compile_equations(payload)
    return request, verilog


def _compile_equations(
    payload: Mapping[str, object],
) -> tuple[EquationCompileRequest, EquationNeuron, str]:
    """Keep the model that produced these bytes for the job's numeric contract."""
    request = _compile_request_from_payload(payload)
    refuse_compile_work_over_bound(request.equations, request.threshold, request.reset)
    neuron, verilog = equation_to_fpga(
        *request.equations,
        threshold=request.threshold,
        reset=request.reset,
        params=request.params,
        init=request.init,
        module_name=request.module_name,
        detection=request.detection,
        data_width=_EQUATION_FORMAT.total_bits,
        fraction=_EQUATION_FORMAT.fraction_bits,
    )
    return request, neuron, verilog


class EquationCompileRequest:
    """Validated JSON payload for an equation compile."""

    def __init__(
        self,
        *,
        equations: list[str],
        threshold: str | None,
        reset: str | None,
        params: dict[str, float] | None,
        init: dict[str, float] | None,
        module_name: str,
        detection: EventDetection = DEFAULT_EVENT_DETECTION,
    ) -> None:
        self.equations = equations
        self.threshold = threshold
        self.reset = reset
        self.params = params
        self.init = init
        self.module_name = module_name
        self.detection: EventDetection = detection


def _compile_request_from_payload(payload: Mapping[str, object]) -> EquationCompileRequest:
    reset = _optional_string_field(payload, "reset")
    return EquationCompileRequest(
        equations=_string_list_field(payload, "equations"),
        threshold=_optional_string_field(payload, "threshold"),
        reset=reset,
        params=_optional_float_mapping_field(payload, "params"),
        init=_optional_float_mapping_field(payload, "init"),
        module_name=_string_field(payload, "module_name", default="sc_neuron"),
        detection=read_event_detection(payload.get("detection"), reset),
    )


def _string_list_field(payload: Mapping[str, object], key: str) -> list[str]:
    value = payload.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"Studio compile payload field {key!r} must be a non-empty list.")
    strings: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"Studio compile payload field {key!r} must contain strings.")
        if not item.strip():
            raise AuthoredRefusal(f"{key} holds a blank text; write an equation in each")
        strings.append(item)
    return strings


def _optional_string_field(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"Studio compile payload field {key!r} must be a string or null.")
    return value


def _string_field(payload: Mapping[str, object], key: str, *, default: str) -> str:
    value = payload.get(key, default)
    if not isinstance(value, str):
        raise ValueError(f"Studio compile payload field {key!r} must be a string.")
    if not value.strip():
        raise AuthoredRefusal(f"{key} is blank; write a name or leave the field out")
    return value


def _optional_float_mapping_field(
    payload: Mapping[str, object],
    key: str,
) -> dict[str, float] | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"Studio compile payload field {key!r} must be an object or null.")
    parsed: dict[str, float] = {}
    for raw_name, raw_value in value.items():
        if not isinstance(raw_name, str):
            raise ValueError(f"Studio compile payload field {key!r} contains an invalid name.")
        if not raw_name.strip():
            raise AuthoredRefusal(f"{key} holds a value under a blank name")
        if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
            raise ValueError(f"Studio compile payload field {key!r} contains a non-numeric value.")
        parsed[raw_name] = float(raw_value)
    return parsed


def _serialize_worker_result(result: Mapping[str, object]) -> str:
    return json.dumps(dict(result), sort_keys=True, default=str, allow_nan=False)


__all__ = [
    "COMPILE_PROCESS_TASK",
    "EquationCompileRequest",
    "compile_equation_payload",
    "run_compile_process_task",
]
