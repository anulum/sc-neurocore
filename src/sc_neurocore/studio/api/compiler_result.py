# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Native compiler response decoding

"""Validate untrusted process results before projecting compiler HTTP responses."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi import HTTPException
from pydantic import ValidationError

from sc_neurocore.studio.platform.equation_ir_process import (
    EquationIRWorkerRefusal,
    EquationIRWorkerResult,
)
from sc_neurocore.studio.platform.nir_compile_process import NirCompileRefusal


def decode_equation_ir_response(response: Mapping[str, object]) -> dict[str, object]:
    """Decode a completed process result and project its public response.

    Parameters
    ----------
    response : Mapping of str to object
        JSON-decoded process envelope with the runtime's optional job receipt.
        Completion of a process does not establish validity of its domain result.

    Returns
    -------
    dict[str, object]
        Validated compiler result and the original runtime receipt.

    Raises
    ------
    HTTPException
        Sanitized status 500 for a malformed worker envelope, or the validated
        controlled refusal status with its reason and original job receipt.
    """
    receipt = response.get("studio_job_receipt")
    try:
        outcome = EquationIRWorkerResult.model_validate(
            {key: value for key, value in response.items() if key != "studio_job_receipt"}
        ).root
    except ValidationError as exc:
        raise HTTPException(500, "studio_compiler_result_invalid") from exc
    if isinstance(outcome, EquationIRWorkerRefusal):
        raise HTTPException(
            outcome.refusal.status_code,
            {**outcome.refusal.model_dump(), "studio_job_receipt": receipt},
        )
    return {**outcome.result.model_dump(mode="json"), "studio_job_receipt": receipt}


def decode_nir_compile_response(response: dict[str, Any]) -> dict[str, Any]:
    """Return a compiled network, or answer the refusal of its graph.

    Parameters
    ----------
    response : dict[str, Any]
        JSON-decoded result of a finished NIR compile job.

    Returns
    -------
    dict[str, Any]
        The response itself, when the job compiled the graph.

    Raises
    ------
    HTTPException
        Status 422 with ``detail.reason`` when the graph was refused, status 500
        when the refusal is malformed.
    """
    if "refused" not in response:
        return response
    try:
        refusal = NirCompileRefusal.model_validate(response)
    except ValidationError as exc:
        raise HTTPException(500, "studio_compiler_result_invalid") from exc
    raise HTTPException(422, {"reason": refusal.refused})
