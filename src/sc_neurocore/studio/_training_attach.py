# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training weight-attach orchestration

"""Orchestrate warm-start and live attachment of verified training weights."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from sc_neurocore.studio._training_control import (
    _get_training_status,
    _register_job,
)
from sc_neurocore.studio._training_job import TrainingJob
from sc_neurocore.studio.platform.jobs import (
    StudioJobArtifactUnavailable,
    StudioJobRejected,
)
from sc_neurocore.studio.platform.training_weights import (
    STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_OWNER,
    TRAINING_WEIGHT_ARTIFACT_PATH,
    TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
    build_training_weight_restore_plan,
    is_training_run,
    training_architecture_fingerprint,
)
from sc_neurocore.studio.training_contract import (
    ResolvedTrainingConfig,
    TrainingConfigError,
    resolve_training_config,
)
from sc_neurocore.studio.platform.studio_job_service import StudioJobService

_LIVE_ATTACH_WEIGHTS_SEED = "model_state.pt"
_LIVE_ATTACH_METADATA_SEED = "model_state.json"


def _refuse_other_resume(
    source_config: Mapping[str, object], resolved: ResolvedTrainingConfig
) -> None:
    """Refuse to continue a run with other event data or without a further epoch.

    A job record from before the configuration was kept states neither, so its position is
    judged by the worker alone.
    """
    if (
        resolved.event_data is not None
        and source_config.get("event_data") != resolved.event_data.to_dict()
    ):
        raise TrainingConfigError(
            "event_data",
            "exact resume requires the source manifest, split and encoder unchanged.",
        )
    finished = source_config.get("epochs")
    if isinstance(finished, int) and resolved.epochs <= finished:
        raise TrainingConfigError(
            "epochs",
            f"the source run finished {finished}, so an exact resume needs a total of at least"
            f" {finished + 1}. A warm start may train for any number.",
        )


def _start_training_attach(
    source_job_id: str,
    config: dict[str, Any],
    job_manager: StudioJobService,
    *,
    expected_config_sha256: str | None = None,
    mode: str = "warm_start",
) -> dict[str, Any]:
    """Start a job seeded with verified source weights.

    ``mode`` chooses between the two operations, which are different runs:
    ``warm_start`` begins a new run from those weights with a fresh optimiser
    and generator at epoch zero, and ``exact_resume`` continues the source run
    from its recorded position. A resume without a further epoch is refused
    here, and one into a different configuration or architecture by the worker
    rather than approximated.
    """
    from sc_neurocore.studio.platform.training_process import (
        TRAINING_ATTACH_PROCESS_TASK,
        TRAINING_ATTACH_SEED_METADATA_PATH,
        TRAINING_ATTACH_SEED_WEIGHTS_PATH,
    )

    resolved = resolve_training_config(config)
    if resolved.model_kind != "spiking":
        raise TrainingConfigError(
            "model_kind", "a qcfs_conversion run starts from fresh weights, never attached ones."
        )
    if resolved.event_data is not None:
        from sc_neurocore.studio._event_training_runtime import verify_event_training_data

        verify_event_training_data(resolved.event_data)
    config = dict(resolved.to_public_dict())

    status_payload = _get_training_status(source_job_id, job_manager)
    if "status" not in status_payload:
        return {"error": "training_job_not_found"}
    weight_checkpoint = status_payload.get("weight_checkpoint")
    if not isinstance(weight_checkpoint, dict):
        return {"error": "training_weight_checkpoint_unavailable"}
    source_status = cast(str, status_payload["status"])

    if mode == "exact_resume":
        _refuse_other_resume(job_manager.record(source_job_id).training_config or {}, resolved)

    restore_plan = build_training_weight_restore_plan(
        source_job_id=source_job_id,
        source_status=source_status,
        weight_checkpoint=weight_checkpoint,
        expected_config_sha256=expected_config_sha256,
    )
    try:
        metadata_bytes = job_manager.read_artifact(
            source_job_id,
            TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
        ).payload
        weights_bytes = job_manager.read_artifact(
            source_job_id,
            TRAINING_WEIGHT_ARTIFACT_PATH,
        ).payload
    except KeyError:
        return {"error": "training_weight_artifact_not_found"}
    except (StudioJobArtifactUnavailable, ValueError):
        return {"error": "training_weight_artifact_unavailable"}

    fingerprint = training_architecture_fingerprint(config)
    record = job_manager.submit_process_task(
        kind="training",
        owner=STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_OWNER,
        request_id=None,
        task_path=TRAINING_ATTACH_PROCESS_TASK,
        training_config=config,
        payload={
            "config": config,
            "restore_plan": restore_plan.to_public_dict(),
            "architecture_fingerprint": fingerprint,
            "mode": mode,
        },
        seed_inputs={
            TRAINING_ATTACH_SEED_WEIGHTS_PATH: weights_bytes,
            TRAINING_ATTACH_SEED_METADATA_PATH: metadata_bytes,
        },
    )
    proxy = TrainingJob(config, job_id=record.job_id)
    proxy.status = "running"
    _register_job(proxy)
    return {
        "job_id": record.job_id,
        "status": "running",
        "source_job_id": source_job_id,
        "architecture_fingerprint": fingerprint,
        "mode": mode,
    }


def _request_live_training_weight_attach(
    target_job_id: str,
    source_job_id: str,
    job_manager: StudioJobService,
    *,
    expected_config_sha256: str | None = None,
) -> dict[str, Any]:
    """Deliver verified source weights to a running training worker."""
    try:
        target_record = job_manager.record(target_job_id)
    except KeyError:
        return {"error": "training_job_not_found"}
    # Another job is no training run, as for its status, its stop and its checkpoint.
    if not is_training_run(target_record):
        return {"error": "training_job_not_found"}
    if target_record.status != "running" or target_record.execution_model != "process":
        return {"error": "training_job_not_running"}
    # Both configurations come from the job records. The registry of this process knows no run
    # from before a restart, nor one that another Studio process on the same job root started.
    target_config = target_record.training_config
    # A conversion run never polls for weights, so nothing could apply them.
    if (target_config or {}).get("model_kind", "spiking") != "spiking":
        return {"error": "architecture_incompatible"}

    source_status = _get_training_status(source_job_id, job_manager)
    if "status" not in source_status:
        return {"error": "source_job_not_found"}
    weight_checkpoint = source_status.get("weight_checkpoint")
    if not isinstance(weight_checkpoint, dict):
        return {"error": "training_weight_checkpoint_unavailable"}
    source_job_status = cast(str, source_status["status"])

    restore_plan = build_training_weight_restore_plan(
        source_job_id=source_job_id,
        source_status=source_job_status,
        weight_checkpoint=weight_checkpoint,
        expected_config_sha256=expected_config_sha256,
    )
    try:
        source_config = job_manager.record(source_job_id).training_config
        metadata_bytes = job_manager.read_artifact(
            source_job_id,
            TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
        ).payload
        weights_bytes = job_manager.read_artifact(
            source_job_id,
            TRAINING_WEIGHT_ARTIFACT_PATH,
        ).payload
    except KeyError:
        return {"error": "training_weight_artifact_not_found"}
    except (StudioJobArtifactUnavailable, ValueError):
        return {"error": "training_weight_artifact_unavailable"}

    fingerprint = training_architecture_fingerprint(target_config or {})
    if (
        target_config is not None
        and source_config is not None
        and training_architecture_fingerprint(source_config) != fingerprint
    ):
        return {"error": "architecture_incompatible"}

    try:
        job_manager.send_control_command(
            target_job_id,
            command={
                "action": "attach_weights",
                "restore_plan": restore_plan.to_public_dict(),
                "architecture_fingerprint": fingerprint,
                "weights_seed_path": _LIVE_ATTACH_WEIGHTS_SEED,
                "metadata_seed_path": _LIVE_ATTACH_METADATA_SEED,
            },
            seed_inputs={
                _LIVE_ATTACH_WEIGHTS_SEED: weights_bytes,
                _LIVE_ATTACH_METADATA_SEED: metadata_bytes,
            },
        )
    except StudioJobRejected:
        return {"error": "training_job_not_running"}
    return {
        "target_job_id": target_job_id,
        "source_job_id": source_job_id,
        "status": "attach_requested",
        "architecture_fingerprint": fingerprint,
    }
