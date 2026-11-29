# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Sotek. All rights reserved.
# © Code 2020–2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio isolated NIR compilation process task

"""Compile one uploaded NIR HDF5 document inside an isolated Studio process job."""

from __future__ import annotations

import base64
import binascii
import json
from collections.abc import Mapping

from sc_neurocore.studio.nir_compile import compile_nir_file_bytes
from sc_neurocore.studio.platform.action_evidence import write_studio_action_evidence_manifest
from sc_neurocore.studio.platform.jobs import StudioJobContext

NIR_COMPILE_PROCESS_TASK = (
    "sc_neurocore.studio.platform.nir_compile_process:run_nir_compile_process_task"
)


def run_nir_compile_process_task(
    context: StudioJobContext,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Decode and compile one uploaded NIR graph inside a bounded worker subprocess.

    Parameters
    ----------
    context : StudioJobContext
        Active isolated Studio worker context for artefact publication.
    payload : Mapping[str, object]
        Job payload containing ``nir_bytes_b64``, ``module_name`` and ``source_kind``.

    Returns
    -------
    dict[str, object]
        Compiled Verilog artefact mapping matching :func:`compile_nir_file_bytes`.
    """
    encoded = payload.get("nir_bytes_b64")
    module_name = payload.get("module_name")
    source_kind = payload.get("source_kind")
    if (
        not isinstance(encoded, str)
        or not isinstance(module_name, str)
        or not isinstance(source_kind, str)
    ):
        raise ValueError(
            "NIR compile task payload requires string bytes, module_name and source_kind."
        )
    try:
        data = base64.b64decode(encoded.encode("ascii"), validate=True)
    except (UnicodeEncodeError, binascii.Error) as exc:
        raise ValueError("Invalid base64 NIR payload.") from exc

    result: dict[str, object] = compile_nir_file_bytes(
        data,
        module_name=module_name,
        source_kind=source_kind,
    )
    result_artifact = context.write_artifact(
        "compiler/nir-result.json",
        json.dumps(result, allow_nan=False, sort_keys=True).encode("utf-8"),
    )
    write_studio_action_evidence_manifest(
        context,
        action_kind="studio.nir.compile",
        result=result,
        result_artifact=result_artifact,
        evidence_artifact_path="compiler/nir-evidence.json",
        evidence_classification="compile",
        replay_route="POST /api/nir/compile",
    )
    return result
