# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio isolated NIR import process task

"""Read one uploaded NIR file into a Studio graph inside an isolated Studio process job.

HDF5 can end the process that opens a damaged file. The service therefore never
opens an uploaded file itself: it hands the bytes to a worker and gets back the
finished graph, or the reason why there is none.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from sc_neurocore.studio.network_nir import NIRMappingRefused, nir_path_to_graph
from sc_neurocore.studio.nir_compile import MAX_NIR_UPLOAD_BYTES
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import StudioJobRecord

NIR_IMPORT_PROCESS_TASK = (
    "sc_neurocore.studio.platform.nir_import_process:run_nir_import_process_task"
)
NIR_IMPORT_SEED = "import.nir"


def run_nir_import_process_task(
    context: StudioJobContext,
    payload: Mapping[str, object],
) -> dict[str, object]:
    """Read the uploaded file of the job into a Studio graph.

    Parameters
    ----------
    context : StudioJobContext
        Active isolated Studio worker context, which holds the file as the input
        :data:`NIR_IMPORT_SEED`.
    payload : Mapping[str, object]
        Job payload. The file is all that the task needs, so it is empty.

    Returns
    -------
    dict[str, object]
        The result of :func:`sc_neurocore.studio.network_nir.nir_path_to_graph`, or the
        authored reason of a refusal under ``refused``.
    """
    path = context.recording_seed_path(NIR_IMPORT_SEED, max_bytes=MAX_NIR_UPLOAD_BYTES)
    try:
        return nir_path_to_graph(path)
    except NIRMappingRefused as exc:
        return {"refused": str(exc)}
    except MemoryError:
        return {"refused": "reading this NIR file needs more memory than a job may take"}


def imported_nir_graph(record: StudioJobRecord) -> dict[str, Any]:
    """Return the graph of a finished import, or refuse the file.

    Parameters
    ----------
    record : StudioJobRecord
        Final record of a job that ran :func:`run_nir_import_process_task`.

    Returns
    -------
    dict[str, Any]
        ``graph``, ``origin`` and ``notes`` of the imported network.

    Raises
    ------
    NIRMappingRefused
        If the task refused the file, took too long or ended without an answer.
    """
    if record.status == "timed_out":
        raise NIRMappingRefused("reading this NIR file takes longer than a job may run")
    if record.status != "completed" or record.result is None:
        raise NIRMappingRefused("the process that read this NIR file ended without a graph")
    if "refused" in record.result:
        raise NIRMappingRefused(str(record.result["refused"]))
    return record.result
