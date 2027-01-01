# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio training weight checkpoint manifests

"""Path-free metadata contracts for Studio Training Monitor weight artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import cast

from sc_neurocore.studio.platform.evidence_bundle import JsonValue
from sc_neurocore.studio.platform.jobs import (
    StudioJobArtifact,
    StudioJobContext,
    StudioJobRecord,
)
from sc_neurocore.studio.training_refusals import TrainingRefusal

STUDIO_TRAINING_WEIGHT_CHECKPOINT_SCHEMA_VERSION = "studio.training.weight-checkpoint.v1"
STUDIO_TRAINING_WEIGHT_RESTORE_PLAN_SCHEMA_VERSION = "studio.training.weight-restore-plan.v1"
STUDIO_TRAINING_WEIGHT_RESTORE_SCHEMA_VERSION = "studio.training.weight-restore.v1"
STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_SCHEMA_VERSION = "studio.training.weight-restore-attach.v1"
STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION = "studio.training.torch-state-dict.v1"
STUDIO_TRAINING_WEIGHT_RESTORE_OWNER = "studio-training-restore"
STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_OWNER = "studio-training-attach"
STUDIO_TRAINING_WEIGHT_RESTORE_EVIDENCE_CLASSIFICATION = "training"
STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_MODES = ("warm_start", "exact_resume", "live")
TRAINING_WEIGHT_ARTIFACT_PATH = "training/model_state.pt"
TRAINING_WEIGHT_METADATA_ARTIFACT_PATH = "training/model_state.json"
TRAINING_WEIGHT_RESTORE_EVIDENCE_ARTIFACT_PATH = "training/weight-restore.json"
TRAINING_WEIGHT_RESTORE_ATTACH_EVIDENCE_ARTIFACT_PATH = "training/weight-restore-attach.json"
TRAINING_WEIGHT_ARTIFACT_ROUTE_TEMPLATE = "/api/studio/jobs/{job_id}/artifacts/{artifact_path}"
_SHA256_HEX_PATTERN = re.compile(r"^[0-9a-f]{64}$")
TrainingWeightStateLoader = Callable[[bytes], Mapping[str, object]]


def is_training_run(record: StudioJobRecord) -> bool:
    """Return whether a job trains a network.

    The job that restores and verifies the weights of a run is recorded with the kind
    ``training`` too, but it trains nothing and holds no configuration.

    Parameters
    ----------
    record : StudioJobRecord
        Record of the job.

    Returns
    -------
    bool
        True for a run, also for one that starts from attached weights.
    """
    return record.kind == "training" and record.owner != STUDIO_TRAINING_WEIGHT_RESTORE_OWNER


@dataclass(frozen=True, slots=True)
class StudioTrainingWeightCheckpoint:
    """Path-free metadata for a terminal Training Monitor weight artifact.

    Attributes
    ----------
    framework : str
        Framework used to serialize the weight payload.
    format : str
        Serialized payload format.
    architecture : str
        Human-readable model architecture summary.
    parameter_count : int
        Number of serialized model parameters.
    config_sha256 : str
        SHA-256 digest of the canonical training configuration.
    weights_artifact : StudioJobArtifact
        Manifest entry for the binary weight artifact.
    metadata_artifact : StudioJobArtifact
        Manifest entry for the JSON metadata artifact.
    final_metrics : dict[str, JsonValue] | None
        Terminal metric payload associated with the weights.
    schema_version : str, default=STUDIO_TRAINING_WEIGHT_CHECKPOINT_SCHEMA_VERSION
        Schema identifier for this metadata contract.
    """

    framework: str
    format: str
    architecture: str
    parameter_count: int
    config_sha256: str
    weights_artifact: StudioJobArtifact
    metadata_artifact: StudioJobArtifact
    final_metrics: dict[str, JsonValue] | None
    schema_version: str = STUDIO_TRAINING_WEIGHT_CHECKPOINT_SCHEMA_VERSION

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return a path-free JSON-compatible checkpoint summary."""
        return {
            "architecture": self.architecture,
            "config_sha256": self.config_sha256,
            "final_metrics": self.final_metrics,
            "format": self.format,
            "framework": self.framework,
            "metadata_artifact": _artifact_public_dict(self.metadata_artifact),
            "parameter_count": self.parameter_count,
            "schema_version": self.schema_version,
            "weights_artifact": _artifact_public_dict(self.weights_artifact),
        }


@dataclass(frozen=True, slots=True)
class StudioTrainingWeightRestorePlan:
    """Path-free contract for reloading a Training Monitor weight artifact.

    Attributes
    ----------
    source_job_id : str
        Studio job ID that owns the published weight artifacts.
    source_status : str
        Source training job status reported by the checkpoint import.
    config_sha256 : str
        SHA-256 digest of the training configuration associated with weights.
    framework : str
        Framework expected by the weight payload.
    format : str
        Serialized payload format.
    architecture : str
        Human-readable model architecture summary.
    parameter_count : int
        Number of serialized model parameters.
    weights_artifact : dict[str, JsonValue]
        Path-free manifest entry for the binary weight artifact.
    metadata_artifact : dict[str, JsonValue]
        Path-free manifest entry for the JSON metadata artifact.
    artifact_route_template : str, default=TRAINING_WEIGHT_ARTIFACT_ROUTE_TEMPLATE
        Authenticated artifact download route template for this Studio API.
    loader_policy : str, default="download_from_authenticated_artifact_route_and_verify_sha256"
        Required loader trust boundary for clients that materialize weights.
    schema_version : str, default=STUDIO_TRAINING_WEIGHT_RESTORE_PLAN_SCHEMA_VERSION
        Schema identifier for this restore-plan contract.
    """

    source_job_id: str
    source_status: str
    config_sha256: str
    framework: str
    format: str
    architecture: str
    parameter_count: int
    weights_artifact: dict[str, JsonValue]
    metadata_artifact: dict[str, JsonValue]
    artifact_route_template: str = TRAINING_WEIGHT_ARTIFACT_ROUTE_TEMPLATE
    loader_policy: str = "download_from_authenticated_artifact_route_and_verify_sha256"
    schema_version: str = STUDIO_TRAINING_WEIGHT_RESTORE_PLAN_SCHEMA_VERSION

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return a JSON-compatible restore plan without local paths."""
        return {
            "architecture": self.architecture,
            "artifact_route_template": self.artifact_route_template,
            "config_sha256": self.config_sha256,
            "format": self.format,
            "framework": self.framework,
            "loader_policy": self.loader_policy,
            "metadata_artifact": dict(self.metadata_artifact),
            "parameter_count": self.parameter_count,
            "restore_ready": True,
            "schema_version": self.schema_version,
            "source_job_id": self.source_job_id,
            "source_status": self.source_status,
            "weights_artifact": dict(self.weights_artifact),
        }


@dataclass(frozen=True, slots=True)
class StudioTrainingWeightMaterialization:
    """Trusted in-memory materialization of verified training weights.

    Attributes
    ----------
    source_job_id : str
        Studio job ID that owns the source weight artifacts.
    config_sha256 : str
        SHA-256 digest of the training configuration associated with weights.
    framework : str
        Framework used by the trusted loader.
    format : str
        Serialized payload format consumed by the trusted loader.
    architecture : str
        Human-readable model architecture summary.
    parameter_count : int
        Number of parameters declared by the checkpoint metadata.
    state_dict : Mapping[str, object]
        In-memory state dictionary returned by the trusted loader.
    weights_sha256 : str
        Verified SHA-256 digest of the binary weight payload.
    metadata_sha256 : str
        Verified SHA-256 digest of the metadata payload.
    schema_version : str, default="studio.training.weight-materialization.v1"
        Schema identifier for this materialization contract.
    """

    source_job_id: str
    config_sha256: str
    framework: str
    format: str
    architecture: str
    parameter_count: int
    state_dict: Mapping[str, object]
    weights_sha256: str
    metadata_sha256: str
    schema_version: str = "studio.training.weight-materialization.v1"

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return path-free materialization metadata without tensor payloads."""
        return {
            "architecture": self.architecture,
            "config_sha256": self.config_sha256,
            "format": self.format,
            "framework": self.framework,
            "loaded_key_count": len(self.state_dict),
            "metadata_sha256": self.metadata_sha256,
            "parameter_count": self.parameter_count,
            "schema_version": self.schema_version,
            "source_job_id": self.source_job_id,
            "weights_sha256": self.weights_sha256,
        }


def write_training_weight_checkpoint(
    context: StudioJobContext,
    *,
    weights_payload: bytes,
    config: Mapping[str, object],
    architecture: str,
    parameter_count: int,
    final_metrics: Mapping[str, object] | None,
) -> StudioTrainingWeightCheckpoint:
    """Write binary training weights and path-free metadata artifacts.

    Parameters
    ----------
    context : StudioJobContext
        Confined Studio job context that owns artifact publication.
    weights_payload : bytes
        Serialized weight payload. The context enforces the byte ceiling.
    config : Mapping[str, object]
        Training configuration used to produce the weights.
    architecture : str
        Human-readable architecture summary.
    parameter_count : int
        Number of model parameters represented by ``weights_payload``.
    final_metrics : Mapping[str, object] | None
        Terminal training metrics attached to the checkpoint metadata.

    Returns
    -------
    StudioTrainingWeightCheckpoint
        Path-free summary suitable for status and checkpoint API payloads.

    Raises
    ------
    TrainingRefusal
        If there are no weights, or their number is invalid.

    Notes
    -----
    A called function raises ``ValueError`` if the payload is empty, metadata is not portable JSON,
    or the context rejects either artefact.
    """
    if not weights_payload:
        raise TrainingRefusal("Training weight checkpoint payload is empty.")
    if not _valid_count(parameter_count):
        raise TrainingRefusal("Training weight checkpoint parameter count is invalid.")
    config_payload = _json_object(config, "Training weight checkpoint config must be JSON.")
    metrics_payload = (
        None
        if final_metrics is None
        else _json_object(final_metrics, "Training weight checkpoint metrics must be JSON.")
    )
    architecture = _required_non_empty_string(architecture, "architecture")
    metadata_payload: dict[str, JsonValue] = {
        "architecture": architecture,
        "config_sha256": _sha256_json(config_payload),
        "final_metrics": metrics_payload,
        "format": "torch_state_dict",
        "framework": "pytorch",
        "parameter_count": parameter_count,
        "schema_version": STUDIO_TRAINING_WEIGHT_CHECKPOINT_SCHEMA_VERSION,
    }

    def encode_metadata(artifact: StudioJobArtifact) -> str:
        """Bind the checked weights to the same portable metadata as the public summary."""
        return json.dumps(
            {**metadata_payload, "weights_artifact": _artifact_public_dict(artifact)},
            sort_keys=True,
            allow_nan=False,
        )

    weights_artifact, metadata_artifact = context.write_artifact_with_metadata(
        TRAINING_WEIGHT_ARTIFACT_PATH,
        weights_payload,
        metadata_path=TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
        encode_metadata=encode_metadata,
    )
    return StudioTrainingWeightCheckpoint(
        framework=cast(str, metadata_payload["framework"]),
        format=cast(str, metadata_payload["format"]),
        architecture=cast(str, metadata_payload["architecture"]),
        parameter_count=parameter_count,
        config_sha256=cast(str, metadata_payload["config_sha256"]),
        weights_artifact=weights_artifact,
        metadata_artifact=metadata_artifact,
        final_metrics=metrics_payload,
    )


def build_training_weight_restore_plan(
    *,
    source_job_id: str,
    source_status: str,
    weight_checkpoint: Mapping[str, object],
    expected_config_sha256: str | None = None,
) -> StudioTrainingWeightRestorePlan:
    """Build a safe restore plan from validated weight metadata.

    Parameters
    ----------
    source_job_id : str
        Studio job ID that owns the published training weight artifacts.
    source_status : str
        Source training job status associated with the checkpoint.
    weight_checkpoint : Mapping[str, object]
        Path-free weight metadata from a portable training checkpoint.
    expected_config_sha256 : str | None, default=None
        Optional training config digest that the metadata must match.

    Returns
    -------
    StudioTrainingWeightRestorePlan
        Path-free restore plan that identifies the authenticated artifact route
        and digest checks required before a client materializes weights.

    Notes
    -----
    A called function raises ``ValueError`` if source metadata is missing or the weight checkpoint
    is invalid.
    """
    metadata = validate_training_weight_checkpoint_metadata(
        weight_checkpoint,
        expected_config_sha256=expected_config_sha256,
    )
    weights_artifact = _required_artifact_dict(metadata, "weights_artifact")
    metadata_artifact = _required_artifact_dict(metadata, "metadata_artifact")
    return StudioTrainingWeightRestorePlan(
        source_job_id=_required_non_empty_string(source_job_id, "source_job_id"),
        source_status=_required_non_empty_string(source_status, "source_status"),
        config_sha256=cast(str, metadata["config_sha256"]),
        framework=cast(str, metadata["framework"]),
        format=cast(str, metadata["format"]),
        architecture=cast(str, metadata["architecture"]),
        parameter_count=cast(int, metadata["parameter_count"]),
        weights_artifact=weights_artifact,
        metadata_artifact=metadata_artifact,
    )


def materialize_training_weight_payload(
    *,
    restore_plan: Mapping[str, object],
    metadata_payload: bytes,
    weights_payload: bytes,
    trusted_loader: TrainingWeightStateLoader,
) -> StudioTrainingWeightMaterialization:
    """Validate and materialize a Training Monitor weight payload in memory.

    Parameters
    ----------
    restore_plan : Mapping[str, object]
        ``studio.training.weight-restore-plan.v1`` object produced by a
        validated checkpoint import.
    metadata_payload : bytes
        Raw bytes fetched from the authenticated metadata artifact route.
    weights_payload : bytes
        Raw bytes fetched from the authenticated weight artifact route.
    trusted_loader : TrainingWeightStateLoader
        Loader that deserializes ``weights_payload`` after all schema, size,
        and digest checks pass. Production PyTorch integrations should use a
        loader that restricts deserialization to state dictionaries.

    Returns
    -------
    StudioTrainingWeightMaterialization
        Verified, path-free in-memory materialization metadata plus the loaded
        state dictionary.

    Raises
    ------
    ValueError
        If the restore plan, metadata payload, artifact digests, artifact
        sizes, or loader output is invalid.
    TrainingRefusal
        If the artefact, the architecture or the number of parameters differs from the plan.
    """
    plan = _validate_restore_plan(restore_plan)
    metadata_artifact = _required_artifact_dict(plan, "metadata_artifact")
    weights_artifact = _required_artifact_dict(plan, "weights_artifact")
    _verify_artifact_payload(metadata_payload, metadata_artifact, "metadata_artifact")
    _verify_artifact_payload(weights_payload, weights_artifact, "weights_artifact")

    metadata_json = _metadata_payload_object(metadata_payload)
    metadata_for_validation = dict(metadata_json)
    metadata_for_validation["metadata_artifact"] = dict(metadata_artifact)
    metadata = validate_training_weight_checkpoint_metadata(
        metadata_for_validation,
        expected_config_sha256=cast(str, plan["config_sha256"]),
    )
    own_entry = _required_artifact_dict(metadata, "metadata_artifact")
    # Named invariant (owner ruling 2026-12-18): the metadata was validated with the plan's entry
    # put in the place of its own, and the validator returns a copy of what it was given.
    if own_entry != metadata_artifact:  # pragma: no cover - named invariant
        raise ValueError("Training weight metadata artifact does not match restore plan.")
    if _required_artifact_dict(metadata, "weights_artifact") != weights_artifact:
        raise TrainingRefusal("Training weight artifact does not match restore plan.")

    if metadata["architecture"] != plan["architecture"]:
        raise TrainingRefusal("Training weight architecture does not match restore plan.")
    if metadata["parameter_count"] != plan["parameter_count"]:
        raise TrainingRefusal("Training weight parameter count does not match restore plan.")

    state_dict = _loaded_state_dict(trusted_loader(weights_payload))
    return StudioTrainingWeightMaterialization(
        source_job_id=cast(str, plan["source_job_id"]),
        config_sha256=cast(str, plan["config_sha256"]),
        framework=cast(str, plan["framework"]),
        format=cast(str, plan["format"]),
        architecture=cast(str, plan["architecture"]),
        parameter_count=cast(int, plan["parameter_count"]),
        state_dict=state_dict,
        weights_sha256=cast(str, weights_artifact["sha256"]),
        metadata_sha256=cast(str, metadata_artifact["sha256"]),
    )


def build_training_weight_restore_evidence(
    materialization: StudioTrainingWeightMaterialization,
    *,
    source_status: str,
) -> dict[str, JsonValue]:
    """Wrap a verified weight materialization as path-free restore evidence.

    The returned object is the ``studio.training.weight-restore.v1`` payload that
    a restore job persists as a confined evidence artifact. It carries only the
    verified digests, parameter counts, and loaded-key totals from the
    materialization; the in-memory tensor state dictionary is never serialized.

    Parameters
    ----------
    materialization : StudioTrainingWeightMaterialization
        Verified, path-free materialization returned by
        :func:`materialize_training_weight_payload`.
    source_status : str
        Terminal status of the source training job that owns the restored
        weight artifacts.

    Returns
    -------
    dict[str, JsonValue]
        JSON-compatible restore evidence classified as training evidence with a
        completed terminal status.

    Notes
    -----
    A called function raises ``ValueError`` if ``source_status`` is empty.
    """
    return {
        "schema_version": STUDIO_TRAINING_WEIGHT_RESTORE_SCHEMA_VERSION,
        "evidence_classification": STUDIO_TRAINING_WEIGHT_RESTORE_EVIDENCE_CLASSIFICATION,
        "status": "completed",
        "source_job_id": materialization.source_job_id,
        "source_status": _required_non_empty_string(source_status, "source_status"),
        "materialization": materialization.to_public_dict(),
    }


def validate_training_weight_restore_evidence(
    payload: Mapping[str, object],
) -> dict[str, JsonValue]:
    """Validate a path-free ``studio.training.weight-restore.v1`` evidence object.

    Parameters
    ----------
    payload : Mapping[str, object]
        Candidate restore evidence object from a Studio API response or import.

    Returns
    -------
    dict[str, JsonValue]
        The JSON-compatible, validated restore evidence object.

    Raises
    ------
    TrainingRefusal
        If the evidence has another form or class, or is not complete.

    Notes
    -----
    A called function raises ``ValueError`` if the schema, classification, status, source
    identifiers, or embedded materialization summary are invalid.
    """
    evidence = _json_object(payload, "Training weight restore evidence must be JSON.")
    if evidence.get("schema_version") != STUDIO_TRAINING_WEIGHT_RESTORE_SCHEMA_VERSION:
        raise TrainingRefusal("Training weight restore evidence schema is unsupported.")
    if (
        evidence.get("evidence_classification")
        != STUDIO_TRAINING_WEIGHT_RESTORE_EVIDENCE_CLASSIFICATION
    ):
        raise TrainingRefusal("Training weight restore evidence classification is invalid.")
    if evidence.get("status") != "completed":
        raise TrainingRefusal("Training weight restore evidence must be completed.")
    source_job_id = _required_json_string(evidence, "source_job_id")
    _required_json_string(evidence, "source_status")
    _validate_materialization_summary(evidence.get("materialization"), source_job_id)
    return evidence


def training_architecture_fingerprint(config: Mapping[str, object]) -> str:
    """Return a SHA-256 fingerprint of a training config's architecture fields.

    The fingerprint folds only the configuration fields that determine the model
    state-dictionary shape (dataset, hidden layer widths, and the learnable
    beta/threshold flags, plus event input/output dimensions and a model kind
    other than ``spiking``). Two
    configurations whose fingerprints match produce
    architecturally compatible models, so the fingerprint identifies whether
    restored weights can be attached to a target training configuration.

    Parameters
    ----------
    config : Mapping[str, object]
        Training configuration following the ``/api/training/start`` contract.

    Returns
    -------
    str
        SHA-256 hex digest of the canonical architecture field projection.
    """
    raw_hidden = config.get("hidden", [128])
    # An empty list is the direct input-to-output network, not the default width.
    hidden: list[JsonValue] = (
        [int(width) for width in raw_hidden] if isinstance(raw_hidden, list | tuple) else [128]
    )
    projection: dict[str, JsonValue] = {
        "dataset": str(config.get("dataset", "synthetic")),
        "hidden": hidden,
        "learn_beta": bool(config.get("learn_beta", False)),
        "learn_threshold": bool(config.get("learn_threshold", False)),
    }
    # Absent for spiking runs, so their fingerprints are unchanged.
    model_kind = config.get("model_kind", "spiking")
    if model_kind != "spiking":
        projection["model_kind"] = str(model_kind)
    if config.get("event_data") is not None:
        from sc_neurocore.studio.training_contract import resolve_training_config

        resolved = resolve_training_config(config)
        # Named invariant (owner ruling 2026-12-18): resolve_training_config refuses an event
        # declaration for a static dataset and returns a contract for every event dataset.
        if resolved.event_data is not None:  # pragma: no branch - named invariant
            projection["input_channels"] = resolved.event_data.encoder.channels
            projection["output_classes"] = resolved.event_data.manifest.dataset.classes
    return _sha256_json(projection)


def build_training_weight_restore_attach_evidence(
    materialization: StudioTrainingWeightMaterialization,
    *,
    mode: str,
    target_job_id: str,
    target_architecture: str,
    target_parameter_count: int,
    architecture_fingerprint: str,
) -> dict[str, JsonValue]:
    """Wrap a verified materialization as path-free attach evidence.

    The returned ``studio.training.weight-restore-attach.v1`` object records that
    verified weights were attached to a target training job. It carries only the
    verified digests from the materialization, the target job identity, the
    resolved target architecture, and the architecture fingerprint that gated
    compatibility; the in-memory tensor state dictionary is never serialized.

    Parameters
    ----------
    materialization : StudioTrainingWeightMaterialization
        Verified, path-free materialization returned by
        :func:`materialize_training_weight_payload`.
    mode : str
        Attach delivery mode: ``warm_start``, ``exact_resume`` or ``live``.
    target_job_id : str
        Studio job ID that received the attached weights.
    target_architecture : str
        Resolved architecture summary of the target model.
    target_parameter_count : int
        Number of parameters in the target model.
    architecture_fingerprint : str
        SHA-256 architecture fingerprint that gated the attach.

    Returns
    -------
    dict[str, JsonValue]
        JSON-compatible attach evidence classified as training evidence with a
        completed terminal status.

    Raises
    ------
    TrainingRefusal
        If the mode, the number of parameters or the fingerprint is invalid.

    Notes
    -----
    A called function raises ``ValueError`` if the mode, target identifiers, or fingerprint are
    invalid.
    """
    if mode not in STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_MODES:
        raise TrainingRefusal("Training weight restore attach mode is unsupported.")
    if not _valid_count(target_parameter_count):
        raise TrainingRefusal("Training weight restore attach parameter count is invalid.")
    if not _SHA256_HEX_PATTERN.fullmatch(architecture_fingerprint):
        raise TrainingRefusal("Training weight restore attach fingerprint is invalid.")
    return {
        "schema_version": STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_SCHEMA_VERSION,
        "evidence_classification": STUDIO_TRAINING_WEIGHT_RESTORE_EVIDENCE_CLASSIFICATION,
        "status": "completed",
        "mode": mode,
        "source_job_id": materialization.source_job_id,
        "target_job_id": _required_non_empty_string(target_job_id, "target_job_id"),
        "target_architecture": _required_non_empty_string(
            target_architecture, "target_architecture"
        ),
        "target_parameter_count": target_parameter_count,
        "architecture_fingerprint": architecture_fingerprint,
        "materialization": materialization.to_public_dict(),
    }


def validate_training_weight_restore_attach_evidence(
    payload: Mapping[str, object],
) -> dict[str, JsonValue]:
    """Validate a ``studio.training.weight-restore-attach.v1`` evidence object.

    Parameters
    ----------
    payload : Mapping[str, object]
        Candidate attach evidence object from a Studio API response or import.

    Returns
    -------
    dict[str, JsonValue]
        The JSON-compatible, validated attach evidence object.

    Raises
    ------
    TrainingRefusal
        If the evidence has another form, class or mode, is not complete, or its fingerprint or
        number of parameters is invalid.

    Notes
    -----
    A called function raises ``ValueError`` if the schema, classification, status, mode, target
    identifiers, fingerprint, or embedded materialization summary are invalid.
    """
    evidence = _json_object(payload, "Training weight restore attach evidence must be JSON.")
    if evidence.get("schema_version") != STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_SCHEMA_VERSION:
        raise TrainingRefusal("Training weight restore attach evidence schema is unsupported.")
    if (
        evidence.get("evidence_classification")
        != STUDIO_TRAINING_WEIGHT_RESTORE_EVIDENCE_CLASSIFICATION
    ):
        raise TrainingRefusal("Training weight restore attach evidence classification is invalid.")
    if evidence.get("status") != "completed":
        raise TrainingRefusal("Training weight restore attach evidence must be completed.")
    if evidence.get("mode") not in STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_MODES:
        raise TrainingRefusal("Training weight restore attach evidence mode is unsupported.")
    source_job_id = _required_json_string(evidence, "source_job_id")
    _required_json_string(evidence, "target_job_id")
    _required_json_string(evidence, "target_architecture")
    fingerprint = evidence.get("architecture_fingerprint")
    if not isinstance(fingerprint, str) or not _SHA256_HEX_PATTERN.fullmatch(fingerprint):
        raise TrainingRefusal("Training weight restore attach fingerprint is invalid.")
    target_parameter_count = evidence.get("target_parameter_count")
    if not _valid_count(target_parameter_count):
        raise TrainingRefusal("Training weight restore attach parameter count is invalid.")
    _validate_materialization_summary(evidence.get("materialization"), source_job_id)
    return evidence


def _validate_materialization_summary(
    materialization: object, source_job_id: str
) -> dict[str, JsonValue]:
    """Validate an embedded path-free weight materialization summary."""
    if not isinstance(materialization, Mapping):
        raise TrainingRefusal("Training weight restore evidence requires materialization.")
    summary = _json_object(
        materialization,
        "Training weight restore materialization must be JSON.",
    )
    if summary.get("schema_version") != "studio.training.weight-materialization.v1":
        raise TrainingRefusal("Training weight restore materialization schema is unsupported.")
    if summary.get("source_job_id") != source_job_id:
        raise TrainingRefusal("Training weight materialization source job does not match evidence.")
    _validate_materialized_model(summary)
    config_sha256 = summary.get("config_sha256")
    if not isinstance(config_sha256, str) or not _SHA256_HEX_PATTERN.fullmatch(config_sha256):
        raise TrainingRefusal("Training weight restore materialization config digest is invalid.")
    for digest_field in ("weights_sha256", "metadata_sha256"):
        digest = summary.get(digest_field)
        if not isinstance(digest, str) or not _SHA256_HEX_PATTERN.fullmatch(digest):
            raise TrainingRefusal(
                f"Training weight restore materialization {digest_field} is invalid."
            )
    if not _valid_count(summary.get("parameter_count")):
        raise TrainingRefusal("Training weight restore materialization parameter count is invalid.")
    loaded_key_count = summary.get("loaded_key_count")
    if not _valid_count(loaded_key_count):
        raise TrainingRefusal("Training weight restore materialization key count is invalid.")
    return summary


def _validate_materialized_model(summary: Mapping[str, JsonValue]) -> None:
    """Check the model fields emitted by the supported state dictionary reader."""
    architecture = summary.get("architecture")
    if not isinstance(architecture, str) or not architecture:
        raise TrainingRefusal("Training weight materialization requires architecture.")
    if summary.get("framework") != "pytorch":
        raise TrainingRefusal("Training weight materialization framework is unsupported.")
    if summary.get("format") != "torch_state_dict":
        raise TrainingRefusal("Training weight materialization format is unsupported.")


def validate_training_weight_checkpoint_metadata(
    payload: Mapping[str, object],
    *,
    expected_config_sha256: str | None = None,
) -> dict[str, JsonValue]:
    """Validate imported Training Monitor weight metadata.

    Parameters
    ----------
    payload : Mapping[str, object]
        Path-free weight metadata from a ``studio.training.checkpoint.v1``
        payload.
    expected_config_sha256 : str | None, default=None
        Optional checkpoint configuration digest that must match the weight
        metadata configuration digest.

    Returns
    -------
    dict[str, JsonValue]
        JSON-compatible, validated weight metadata.

    Raises
    ------
    TrainingRefusal
        If the metadata has another form, framework or format, lacks the architecture, or its number
        of parameters, digest or metrics are invalid.

    Notes
    -----
    A called function raises ``ValueError`` if the schema, framework, format, config digest,
    artefact paths, artefact sizes, artefact hashes, or metadata payload are invalid.
    """
    metadata = _json_object(
        payload,
        "Training weight checkpoint metadata must be JSON.",
    )
    if metadata.get("schema_version") != STUDIO_TRAINING_WEIGHT_CHECKPOINT_SCHEMA_VERSION:
        raise TrainingRefusal("Training weight checkpoint schema is unsupported.")
    if metadata.get("framework") != "pytorch":
        raise TrainingRefusal("Training weight checkpoint framework is unsupported.")
    if metadata.get("format") != "torch_state_dict":
        raise TrainingRefusal("Training weight checkpoint format is unsupported.")
    architecture = metadata.get("architecture")
    if not isinstance(architecture, str) or not architecture:
        raise TrainingRefusal("Training weight checkpoint requires architecture.")
    parameter_count = metadata.get("parameter_count")
    if not _valid_count(parameter_count):
        raise TrainingRefusal("Training weight checkpoint parameter count is invalid.")
    config_sha256 = metadata.get("config_sha256")
    if not isinstance(config_sha256, str) or not _SHA256_HEX_PATTERN.fullmatch(config_sha256):
        raise TrainingRefusal("Training weight checkpoint config digest is invalid.")
    if expected_config_sha256 is not None and config_sha256 != expected_config_sha256:
        raise TrainingRefusal("Training weight checkpoint config digest mismatch.")
    _validate_artifact_metadata(
        metadata.get("weights_artifact"),
        expected_path=TRAINING_WEIGHT_ARTIFACT_PATH,
        field_name="weights_artifact",
    )
    _validate_artifact_metadata(
        metadata.get("metadata_artifact"),
        expected_path=TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
        field_name="metadata_artifact",
    )
    final_metrics = metadata.get("final_metrics")
    if final_metrics is not None and not isinstance(final_metrics, dict):
        raise TrainingRefusal("Training weight checkpoint metrics must be an object.")
    return metadata


def _validate_restore_plan(payload: Mapping[str, object]) -> dict[str, JsonValue]:
    """Return a validated weight restore plan."""
    plan = _json_object(payload, "Training weight restore plan must be JSON.")
    if plan.get("schema_version") != STUDIO_TRAINING_WEIGHT_RESTORE_PLAN_SCHEMA_VERSION:
        raise TrainingRefusal("Training weight restore plan schema is unsupported.")
    if plan.get("loader_policy") != "download_from_authenticated_artifact_route_and_verify_sha256":
        raise TrainingRefusal("Training weight restore plan loader policy is unsupported.")
    if plan.get("artifact_route_template") != TRAINING_WEIGHT_ARTIFACT_ROUTE_TEMPLATE:
        raise TrainingRefusal("Training weight restore plan route template is unsupported.")
    for field_name in (
        "source_job_id",
        "source_status",
        "config_sha256",
        "framework",
        "format",
        "architecture",
    ):
        _required_json_string(plan, field_name)
    if not _SHA256_HEX_PATTERN.fullmatch(_required_json_string(plan, "config_sha256")):
        raise TrainingRefusal("Training weight restore plan config digest is invalid.")
    parameter_count = plan.get("parameter_count")
    if not _valid_count(parameter_count):
        raise TrainingRefusal("Training weight restore plan parameter count is invalid.")
    if plan.get("framework") != "pytorch":
        raise TrainingRefusal("Training weight restore plan framework is unsupported.")
    if plan.get("format") != "torch_state_dict":
        raise TrainingRefusal("Training weight restore plan format is unsupported.")
    _validate_artifact_metadata(
        plan.get("weights_artifact"),
        expected_path=TRAINING_WEIGHT_ARTIFACT_PATH,
        field_name="weights_artifact",
    )
    _validate_artifact_metadata(
        plan.get("metadata_artifact"),
        expected_path=TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
        field_name="metadata_artifact",
    )
    return plan


def _verify_artifact_payload(
    payload: bytes,
    artifact: Mapping[str, JsonValue],
    field_name: str,
) -> None:
    """Verify one artifact payload against its path-free manifest entry."""
    size_bytes = artifact.get("size_bytes")
    # Named invariant (owner ruling 2026-12-18): the only caller passes entries of a validated
    # restore plan, and _validate_artifact_metadata has refused any other size.
    if not isinstance(size_bytes, int) or size_bytes <= 0:  # pragma: no cover - named invariant
        raise ValueError(f"Training weight {field_name} size is invalid.")
    if len(payload) != size_bytes:
        raise TrainingRefusal(f"Training weight {field_name} size mismatch.")
    sha256 = artifact.get("sha256")
    is_digest = isinstance(sha256, str) and _SHA256_HEX_PATTERN.fullmatch(sha256) is not None
    # Named invariant (owner ruling 2026-12-18): the only caller passes entries of a validated
    # restore plan, and _validate_artifact_metadata has refused any other digest.
    if not is_digest:  # pragma: no cover - named invariant
        raise ValueError(f"Training weight {field_name} digest is invalid.")
    if _sha256_bytes(payload) != sha256:
        raise TrainingRefusal(f"Training weight {field_name} digest mismatch.")


def _metadata_payload_object(payload: bytes) -> dict[str, JsonValue]:
    """Decode a portable weight metadata payload."""
    try:
        decoded = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TrainingRefusal("Training weight metadata payload is invalid JSON.") from exc
    if not isinstance(decoded, dict):
        raise TrainingRefusal("Training weight metadata payload must be a JSON object.")
    return _json_object(
        cast(Mapping[str, object], decoded),
        "Training weight metadata payload must be JSON.",
    )


def _loaded_state_dict(payload: Mapping[str, object]) -> Mapping[str, object]:
    """Validate trusted loader output as a state dictionary."""
    state_dict = dict(payload)
    for key in state_dict:
        if not isinstance(key, str) or not key:
            raise TrainingRefusal("Training weight loader returned an invalid state key.")
    return state_dict


def _json_object(payload: Mapping[str, object], error_message: str) -> dict[str, JsonValue]:
    """Return a JSON object after recursively validating portable values."""
    return cast(dict[str, JsonValue], _json_value(dict(payload), error_message))


def _artifact_public_dict(artifact: StudioJobArtifact) -> dict[str, JsonValue]:
    """Return a JSON-compatible public artifact manifest entry."""
    return cast(dict[str, JsonValue], artifact.to_public_dict())


def _required_artifact_dict(
    metadata: Mapping[str, JsonValue],
    field_name: str,
) -> dict[str, JsonValue]:
    """Return one validated artifact metadata object from a checkpoint."""
    value = metadata.get(field_name)
    # Named invariant (owner ruling 2026-12-18): every caller passes a validated plan or validated
    # metadata, and _validate_artifact_metadata has refused an entry that is no object.
    if not isinstance(value, dict):  # pragma: no cover - named invariant
        raise ValueError(f"Training weight checkpoint requires {field_name}.")
    return cast(dict[str, JsonValue], dict(value))


def _valid_count(value: object, *, minimum: int = 0) -> bool:
    """Accept integral counts within range while keeping JSON booleans distinct."""
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _validate_artifact_metadata(
    value: object,
    *,
    expected_path: str,
    field_name: str,
) -> None:
    """Validate one path-free artifact manifest entry."""
    if not isinstance(value, dict):
        raise TrainingRefusal(f"Training weight checkpoint requires {field_name}.")
    artifact = _json_object(value, f"Training weight checkpoint {field_name} must be JSON.")
    if artifact.get("relative_path") != expected_path:
        raise TrainingRefusal(f"Training weight checkpoint {field_name} path is invalid.")
    size_bytes = artifact.get("size_bytes")
    if not _valid_count(size_bytes, minimum=1):
        raise TrainingRefusal(f"Training weight checkpoint {field_name} size is invalid.")
    sha256 = artifact.get("sha256")
    if not isinstance(sha256, str) or not _SHA256_HEX_PATTERN.fullmatch(sha256):
        raise TrainingRefusal(f"Training weight checkpoint {field_name} digest is invalid.")


def _json_value(value: object, error_message: str) -> JsonValue:
    """Return a portable JSON value or raise ``ValueError``."""
    if value is None or isinstance(value, str | bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TrainingRefusal(error_message)
        return value
    if isinstance(value, list | tuple):
        return [_json_value(item, error_message) for item in value]
    if isinstance(value, dict):
        result: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TrainingRefusal(error_message)
            result[key] = _json_value(item, error_message)
        return result
    raise TrainingRefusal(error_message)


def _sha256_json(payload: Mapping[str, JsonValue]) -> str:
    """Return the SHA-256 digest of a canonical JSON object."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _sha256_bytes(payload: bytes) -> str:
    """Return the SHA-256 digest of a byte payload."""
    return hashlib.sha256(payload).hexdigest()


def _required_json_string(payload: Mapping[str, JsonValue], field_name: str) -> str:
    """Return a required non-empty string from a JSON object."""
    value = payload.get(field_name)
    if not isinstance(value, str) or not value:
        raise TrainingRefusal(f"Training weight restore plan requires {field_name}.")
    return value


def _required_non_empty_string(value: object, field_name: str) -> str:
    """Return a required non-empty string value."""
    if not isinstance(value, str) or not value:
        raise TrainingRefusal(f"Training weight checkpoint requires {field_name}.")
    return value


__all__ = [
    "STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION",
    "STUDIO_TRAINING_WEIGHT_CHECKPOINT_SCHEMA_VERSION",
    "STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_MODES",
    "STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_OWNER",
    "STUDIO_TRAINING_WEIGHT_RESTORE_ATTACH_SCHEMA_VERSION",
    "STUDIO_TRAINING_WEIGHT_RESTORE_EVIDENCE_CLASSIFICATION",
    "STUDIO_TRAINING_WEIGHT_RESTORE_OWNER",
    "STUDIO_TRAINING_WEIGHT_RESTORE_PLAN_SCHEMA_VERSION",
    "STUDIO_TRAINING_WEIGHT_RESTORE_SCHEMA_VERSION",
    "TRAINING_WEIGHT_ARTIFACT_ROUTE_TEMPLATE",
    "TRAINING_WEIGHT_ARTIFACT_PATH",
    "TRAINING_WEIGHT_METADATA_ARTIFACT_PATH",
    "TRAINING_WEIGHT_RESTORE_ATTACH_EVIDENCE_ARTIFACT_PATH",
    "TRAINING_WEIGHT_RESTORE_EVIDENCE_ARTIFACT_PATH",
    "StudioTrainingWeightCheckpoint",
    "StudioTrainingWeightMaterialization",
    "StudioTrainingWeightRestorePlan",
    "TrainingWeightStateLoader",
    "build_training_weight_restore_attach_evidence",
    "build_training_weight_restore_evidence",
    "build_training_weight_restore_plan",
    "materialize_training_weight_payload",
    "training_architecture_fingerprint",
    "validate_training_weight_checkpoint_metadata",
    "validate_training_weight_restore_attach_evidence",
    "validate_training_weight_restore_evidence",
    "write_training_weight_checkpoint",
]
