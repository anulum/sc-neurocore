# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — named storage process-task authority

"""Bind existing Studio process tasks to exact service owners and API routes.

Storage reads this static catalogue without importing or executing task code.
The policy gateway must still authorize the authenticated requester for the
selected route before any admission. A name alone grants no operation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass

from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.project_dataset_export_request import (
    DATASET_EXPORT_NAMED_TASK,
    DATASET_EXPORT_ROUTE,
    DATASET_EXPORT_TASK_PATH,
    DatasetExportTask,
)
from sc_neurocore.studio.recording_request import (
    RECORDING_NAMED_TASK,
    RECORDING_SUBMIT_ROUTE,
    RECORDING_TASK_PATH,
    RecordingTask,
)


@dataclass(frozen=True, slots=True)
class NamedStudioTask:
    """One reviewed process task and its preserved ledger and route identities.

    ``name`` is the only selectable operation ID. ``kind`` and ``owner``
    preserve the current ledger classification. ``task_path`` is passed to a
    trusted launcher outside storage; ``routes`` constrain policy delegation.
    Constructing this value does not authorize or execute the task.
    """

    name: str
    kind: str
    owner: str
    task_path: str
    routes: tuple[str, ...]
    requester_owned: bool = False

    def owner_for(self, principal_id: str | None) -> str:
        """Derive actor custody from the authenticated delegation when required.

        Service tasks retain their registered owner. Laboratory and candidate
        tasks require a nonempty authenticated actor, never a client-selected owner.
        """
        if not self.requester_owned:
            return self.owner
        if not isinstance(principal_id, str) or not principal_id:
            raise StudioJobRefused("requester-owned task requires authenticated identity")
        return principal_id

    def validate_admission(
        self,
        *,
        authorized_route: str,
        payload: Mapping[str, object],
        admission: Mapping[str, object] | None,
        requester: str | None = None,
    ) -> None:
        """Bind the registered operation and input custody before allocation.

        Both the isolated API facade and authority apply this registered
        contract. Existing service-task payload contracts remain unchanged.
        """
        if self.name == RECORDING_NAMED_TASK:
            recording = RecordingTask.model_validate(dict(payload))
            if (
                authorized_route != RECORDING_SUBMIT_ROUTE
                or not isinstance(admission, Mapping)
                or admission.get("recording_action") != recording.request.action
                or admission.get("recording_max_bytes") != recording.max_bytes
                or recording.request.source.size > recording.max_bytes
                or (
                    (
                        recording.request.source.kind
                        in (
                            "aedat2",
                            "aedat31",
                            "tabular_dvs",
                            "aedat4",
                            "nmnist",
                            "prophesee_raw",
                            "prophesee_hdf5",
                        )
                        or "recording_source_sha256" in admission
                    )
                    and admission.get("recording_source_sha256") != recording.request.source.sha256
                )
            ):
                raise StudioJobRefused("recording action and size must match storage admission")
            return
        if self.name == DATASET_EXPORT_NAMED_TASK:
            export = DatasetExportTask.model_validate(dict(payload))
            if (
                authorized_route != DATASET_EXPORT_ROUTE
                or export.actor != self.owner_for(requester)
                or admission != export.admission()
            ):
                raise StudioJobRefused("dataset export identity and bounds must match admission")
            return
        if self.name == "graph.run":
            if (
                set(payload) != {"graph_sha256", "request_sha256"}
                or not all(
                    isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                    for value in payload.values()
                )
                or not isinstance(admission, Mapping)
                or admission.get("graph_operation") != "simulate"
                or any(admission.get(key) != value for key, value in payload.items())
            ):
                raise StudioJobRefused("graph operation and digests must match admission")
            return
        if self.name in {"candidate.simulate", "candidate.review"}:
            candidate_operation = "simulate" if self.name == "candidate.simulate" else "review"
            if (
                set(payload) != {"request_sha256", "candidate_sha256"}
                or not all(
                    isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                    for value in payload.values()
                )
                or not isinstance(admission, Mapping)
                or admission.get("candidate_operation") != candidate_operation
                or admission.get("request_sha256") != payload.get("request_sha256")
                or admission.get("candidate_sha256") != payload.get("candidate_sha256")
            ):
                raise StudioJobRefused("candidate operation and digests must match admission")
            return
        if self.name != "laboratory.run":
            return
        operation = {
            "/api/fits/jobs": "fit",
            "/api/fits/replay/jobs": "fit_replay",
            "/api/cohorts/jobs": "cohort",
        }.get(authorized_route)
        if (
            operation is None
            or payload.get("operation") != operation
            or not isinstance(admission, Mapping)
            or admission.get("laboratory_task") != operation
        ):
            raise StudioJobRefused(
                "laboratory operation and admission must match the authorized route"
            )


_TASKS = (
    NamedStudioTask(
        RECORDING_NAMED_TASK,
        "analysis",
        "",
        RECORDING_TASK_PATH,
        (RECORDING_SUBMIT_ROUTE,),
        requester_owned=True,
    ),
    NamedStudioTask(
        DATASET_EXPORT_NAMED_TASK,
        "analysis",
        "",
        DATASET_EXPORT_TASK_PATH,
        (DATASET_EXPORT_ROUTE,),
        requester_owned=True,
    ),
    NamedStudioTask(
        "graph.run",
        "analysis",
        "studio-graph",
        "sc_neurocore.studio.graph_job:run_graph_job",
        ("/api/graph/jobs",),
        requester_owned=True,
    ),
    NamedStudioTask(
        "candidate.simulate",
        "analysis",
        "studio-candidate",
        "sc_neurocore.studio.candidate_job_tasks:execute_candidate_simulation_task",
        ("/api/candidates/simulate",),
        requester_owned=True,
    ),
    NamedStudioTask(
        "candidate.review",
        "analysis",
        "studio-candidate",
        "sc_neurocore.studio.candidate_job_tasks:execute_candidate_review_task",
        ("/api/candidates/review-packet",),
        requester_owned=True,
    ),
    NamedStudioTask(
        "host.analysis",
        "analysis",
        "studio-host-analysis",
        "sc_neurocore.studio.api.host_job_tasks:run_host_analysis_task",
        ("/api/studio/host-jobs",),
    ),
    NamedStudioTask(
        "host.compiler",
        "compiler",
        "studio-host-compiler",
        "sc_neurocore.studio.api.host_job_tasks:run_host_compiler_task",
        ("/api/studio/host-jobs",),
    ),
    NamedStudioTask(
        "laboratory.run",
        "analysis",
        "studio-laboratory",
        "sc_neurocore.studio.api.fit_jobs:execute_laboratory_task",
        ("/api/fits/jobs", "/api/fits/replay/jobs", "/api/cohorts/jobs"),
        requester_owned=True,
    ),
    NamedStudioTask(
        "analysis.run",
        "analysis",
        "studio",
        "sc_neurocore.studio.api.analysis_jobs:execute_analysis_process_task",
        ("/api/analysis/jobs",),
        requester_owned=True,
    ),
    NamedStudioTask(
        "model.scan",
        "model_scan",
        "studio",
        "sc_neurocore.studio.api.model_scan_jobs:execute_model_scan_process_task",
        ("/api/models/scan/jobs",),
        requester_owned=True,
    ),
    NamedStudioTask(
        "audit.quarantine_archive",
        "evidence",
        "studio-audit-quarantine",
        "sc_neurocore.studio.api.audit_archive_jobs:execute_quarantine_archive_task",
        ("/api/studio/audit/quarantine/archive",),
    ),
    NamedStudioTask(
        "audit.quarantine_restore",
        "evidence",
        "studio-audit-quarantine-restore",
        "sc_neurocore.studio.api.audit_archive_jobs:execute_quarantine_restore_task",
        ("/api/studio/audit/quarantine/archive/restore",),
    ),
    NamedStudioTask(
        "evidence.bundle",
        "evidence",
        "studio-evidence",
        "sc_neurocore.studio.api.evidence_jobs:execute_evidence_bundle_task",
        ("/api/studio/evidence/bundle",),
    ),
    NamedStudioTask(
        "training.weight_restore",
        "training",
        "studio-training-restore",
        "sc_neurocore.studio.api.training_weight_jobs:execute_training_weight_restore_task",
        ("/api/studio/training/weight-restore",),
    ),
    NamedStudioTask(
        "compiler.compile",
        "compiler",
        "studio-compiler",
        "sc_neurocore.studio.platform.compile_process:run_compile_process_task",
        ("/api/compile",),
    ),
    NamedStudioTask(
        "graph.import_nir",
        "analysis",
        "studio-nir-import",
        "sc_neurocore.studio.platform.nir_import_process:run_nir_import_process_task",
        ("/api/graph/import-nir",),
    ),
    NamedStudioTask(
        "compiler.model_compile",
        "compiler",
        "studio-model-compiler",
        "sc_neurocore.studio.platform.model_compile_process:run_model_compile_process_task",
        ("/api/models/compile",),
    ),
    NamedStudioTask(
        "compiler.model_cosim",
        "compiler",
        "studio-model-cosim",
        "sc_neurocore.studio.platform.model_cosim_process:run_model_cosim_process_task",
        ("/api/models/cosim",),
    ),
    NamedStudioTask(
        "compiler.pipeline",
        "compiler",
        "studio-pipeline",
        "sc_neurocore.studio.platform.pipeline_process:run_pipeline_process_task",
        ("/api/pipeline/run",),
    ),
    NamedStudioTask(
        "synthesis.run",
        "synthesis",
        "studio-synthesis",
        "sc_neurocore.studio.platform.synthesis_process:run_synthesis_process_task",
        ("/api/synth/run",),
    ),
    NamedStudioTask(
        "synthesis.multi_target",
        "synthesis",
        "studio-synthesis",
        "sc_neurocore.studio.platform.synthesis_process:run_multi_target_synthesis_process_task",
        ("/api/synth/multi-target",),
    ),
    NamedStudioTask(
        "synthesis.terminal",
        "synthesis",
        "studio-synthesis-terminal",
        "sc_neurocore.studio.platform.synthesis_process:run_synthesis_terminal_process_task",
        ("/api/synth/terminal",),
    ),
    NamedStudioTask(
        "synthesis.pnr",
        "synthesis",
        "studio-pnr",
        "sc_neurocore.studio.platform.synthesis_process:run_pnr_process_task",
        ("/api/synth/pnr",),
    ),
    NamedStudioTask(
        "training.start",
        "training",
        "studio-training",
        "sc_neurocore.studio.platform.training_process:run_training_process_task",
        ("/api/training/start",),
    ),
    NamedStudioTask(
        "training.attach",
        "training",
        "studio-training-attach",
        "sc_neurocore.studio.platform.training_process:run_training_attach_process_task",
        (
            "/api/studio/training/weight-restore/attach",
            "/api/studio/training/weight-restore/attach/live",
        ),
    ),
)

_BY_NAME = {task.name: task for task in _TASKS}


def resolve_named_studio_task(name: str, *, authorized_route: str) -> NamedStudioTask:
    """Return one exact reviewed task for an already authorized POST route.

    Unknown names and route/task mismatches refuse before any capacity or
    filesystem mutation. The returned ``task_path`` is metadata for a trusted
    launcher, never a module imported by the storage authority.

    Parameters
    ----------
    name : str
        Exact operation identifier supplied by the trusted API adapter.
    authorized_route : str
        Route authenticated and authorized by the service policy gateway.

    Returns
    -------
    NamedStudioTask
        Preserved kind, service owner and launcher task for that route.

    Raises
    ------
    StudioJobRefused
        If the name is invalid, or the task does not belong to this route.

    Notes
    -----
    A called function raises ``ValueError``: Name, route or their exact pairing is not in the
    reviewed catalogue.
    """
    if not isinstance(name, str) or not isinstance(authorized_route, str):
        raise StudioJobRefused("invalid named Studio task selection")
    task = _BY_NAME.get(name)
    if task is None or authorized_route not in task.routes:
        raise StudioJobRefused("named Studio task is not available on this route")
    return task


def named_studio_task_for_path(task_path: str, *, authorized_route: str) -> NamedStudioTask:
    """Return the reviewed task that runs ``task_path`` on an authorised route.

    The isolated API facade keeps the embedded ``submit_process_task``
    signature, whose callers name the task by import path; only a path that
    the catalogue names for this exact route becomes a named submission.

    Notes
    -----
    A called function raises ``ValueError``: no reviewed task runs that path on this route.
    """
    for task in _TASKS:
        if task.task_path == task_path and authorized_route in task.routes:
            return task
    raise StudioJobRefused("named Studio task is not available on this route")
