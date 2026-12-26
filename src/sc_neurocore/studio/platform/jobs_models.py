# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio job contracts

"""Immutable public contracts for the local Studio job sandbox."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import timezone
from typing import TYPE_CHECKING, Literal, TypeAlias

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.platform.jobs_failures import public_job_error

if TYPE_CHECKING:
    from sc_neurocore.studio.platform.jobs_context import StudioJobContext

#: Bumped to v2 when the snapshot gained the recovery states: a consumer
#: reading v1 would have counted an interrupted job as neither active nor
#: failed, and seen no reason why.
JOBS_STATUS_SCHEMA_VERSION = "studio.jobs.status.v2"
JOBS_LIST_SCHEMA_VERSION = "studio.jobs.list.v2"
DEFAULT_STUDIO_JOB_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024
UTC = timezone.utc

StudioJobStatus = Literal[
    "pending",
    "running",
    "completed",
    "failed",
    "cancelling",
    "cancelled",
    "timed_out",
    # Recovery states. A job the ledger found alive after a restart is
    # "interrupted" when its supervisor is provably gone, and "unknown" when
    # this host cannot tell. Neither is ever promoted to "completed".
    "interrupted",
    "unknown",
]
StudioJobExecutionModel = Literal["thread", "process"]
StudioJobTask = Callable[["StudioJobContext"], dict[str, object]]
StudioProcessJobPayload: TypeAlias = Mapping[str, object]
JsonValue: TypeAlias = "str | int | float | bool | None | list[JsonValue] | dict[str, JsonValue]"
STUDIO_SEED_INPUT_DIR = ".studio_seed"
STUDIO_SCRATCH_DIR = ".studio_scratch"
STUDIO_TEMPORARY_DIR = ".studio_temporary"
STUDIO_CONTROL_DIR = ".studio_control"
STUDIO_CONTROL_SEED_DIR = ".studio_control_seed"
STUDIO_CONTROL_COMMAND_FILE = "command.json"
STUDIO_CONTROL_COMMAND_MAX_BYTES = 1024 * 1024
STUDIO_JOB_ID_PATTERN = re.compile(r"\Asj_[0-9a-f]{16}\Z")


class StudioJobRejected(ValueError):
    """Raised when a Studio job request violates the local sandbox policy."""


class StudioJobRefused(StudioJobRejected, AuthoredRefusal):
    """A source-authored job policy refusal, compatible with legacy handlers."""


class StudioJobPurgePending(StudioJobRefused):
    """A purge deleted the record of a job and could not finish the removal of its files."""


class StudioJobConflict(StudioJobRefused):
    """A durable retry identity was already bound to different job content."""


class StudioJobCancelled(RuntimeError):
    """Raised inside a cooperative Studio job when cancellation is requested."""


class StudioJobArtifactUnavailable(RuntimeError):
    """Raised when a declared Studio job artifact cannot be safely served."""


class StudioJobArtifactRefused(StudioJobArtifactUnavailable, AuthoredRefusal):
    """An authored artifact refusal that retains RuntimeError compatibility."""


@dataclass(frozen=True, slots=True)
class StudioJobArtifact:
    """Path-free manifest entry for one Studio job artifact."""

    relative_path: str
    size_bytes: int
    sha256: str

    def to_public_dict(self) -> dict[str, int | str]:
        """Return a path-free JSON representation of this artifact."""
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True, slots=True)
class StudioJobRecord:
    """Immutable public state for one local Studio job."""

    job_id: str
    kind: str
    owner: str
    request_id: str | None
    status: StudioJobStatus
    execution_model: StudioJobExecutionModel
    created_at_utc: str
    started_at_utc: str | None = None
    finished_at_utc: str | None = None
    error: str | None = None
    result: dict[str, object] | None = None
    artifacts: tuple[StudioJobArtifact, ...] = field(default_factory=tuple)
    #: Custody fields the durable ledger owns. ``owner`` is the actor;
    #: ``workspace`` scopes it, so two actors' jobs never answer each other's
    #: reads. The idempotency key makes a resubmission return the first run
    #: instead of starting a second one, and the experiment digest binds a job
    #: to the effective experiment it executes.
    workspace: str = "default"
    idempotency_key: str | None = None
    experiment_sha256: str | None = None
    admission: dict[str, object] = field(default_factory=dict)
    training_config: dict[str, object] | None = None
    lease_owner: str | None = None
    lease_expires_at_utc: str | None = None
    heartbeat_at_utc: str | None = None

    @property
    def public_error(self) -> str | None:
        """Project qualified failure text without changing historical record fields."""
        return public_job_error(self.error)

    def to_public_dict(self) -> dict[str, object]:
        """Return path-free job state suitable for operator APIs."""
        return {
            "admission": self.admission,
            "artifacts": [artifact.to_public_dict() for artifact in self.artifacts],
            "created_at_utc": self.created_at_utc,
            "error": self.public_error,
            "execution_model": self.execution_model,
            "experiment_sha256": self.experiment_sha256,
            "finished_at_utc": self.finished_at_utc,
            "heartbeat_at_utc": self.heartbeat_at_utc,
            "idempotency_key": self.idempotency_key,
            "job_id": self.job_id,
            "kind": self.kind,
            "lease_expires_at_utc": self.lease_expires_at_utc,
            "lease_owner": self.lease_owner,
            "owner": self.owner,
            "request_id": self.request_id,
            "result": self.result,
            "started_at_utc": self.started_at_utc,
            "status": self.status,
            "training_config": self.training_config,
            "workspace": self.workspace,
        }


@dataclass(frozen=True, slots=True)
class StudioJobResourceProfile:
    """Path-free execution limits for one Studio job kind."""

    kind: str
    default_timeout_seconds: float
    max_artifact_bytes: int
    execution_models: tuple[str, ...]

    def to_public_dict(self) -> dict[str, float | int | list[str] | str]:
        """Return a JSON-serializable, path-free resource profile."""
        return {
            "default_timeout_seconds": self.default_timeout_seconds,
            "execution_models": list(self.execution_models),
            "kind": self.kind,
            "max_artifact_bytes": self.max_artifact_bytes,
        }


@dataclass(frozen=True, slots=True)
class StudioJobStatusSnapshot:
    """Path-free aggregate health for the local Studio job manager."""

    configured: bool
    allowed_kinds: tuple[str, ...]
    active_count: int
    completed_count: int
    failed_count: int
    process_count: int
    thread_count: int
    timed_out_count: int
    resource_profiles: tuple[StudioJobResourceProfile, ...]
    #: Jobs a restart found abandoned, and jobs whose supervisor this host
    #: cannot probe. Both are reported rather than hidden among the failures.
    interrupted_count: int = 0
    unknown_count: int = 0
    recovery: tuple[dict[str, str], ...] = ()
    #: How many jobs are running, how many wait, and how many submissions
    #: were refused because both were full.
    admission: dict[str, int] = field(default_factory=dict)
    #: Jobs whose worker was still running after their terminal record.
    unreaped_workers: tuple[str, ...] = ()
    schema_version: str = JOBS_STATUS_SCHEMA_VERSION
    #: Durable purge operations still awaiting safe restoration or cleanup.
    pending_purge_count: int = 0

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-serializable, path-free status snapshot."""
        return {
            "active_count": self.active_count,
            "admission": self.admission,
            "allowed_kinds": list(self.allowed_kinds),
            "completed_count": self.completed_count,
            "configured": self.configured,
            "failed_count": self.failed_count,
            "interrupted_count": self.interrupted_count,
            "pending_purge_count": self.pending_purge_count,
            "process_count": self.process_count,
            "recovery": [dict(decision) for decision in self.recovery],
            "resource_profiles": [profile.to_public_dict() for profile in self.resource_profiles],
            "schema_version": self.schema_version,
            "thread_count": self.thread_count,
            "timed_out_count": self.timed_out_count,
            "unknown_count": self.unknown_count,
            "unreaped_workers": list(self.unreaped_workers),
        }


@dataclass(frozen=True, slots=True)
class StudioJobListSnapshot:
    """Path-free list payload for Studio job operator views."""

    records: tuple[StudioJobRecord, ...]
    schema_version: str = JOBS_LIST_SCHEMA_VERSION

    def to_public_dict(self) -> dict[str, object]:
        """Return JSON-serializable job records without filesystem paths."""
        return {
            "jobs": [record.to_public_dict() for record in self.records],
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True)
class StudioJobArtifactPayload:
    """Verified payload for one declared Studio job artifact."""

    artifact: StudioJobArtifact
    payload: bytes


@dataclass(frozen=True, slots=True)
class StudioJobPurgeRecord:
    """Operator journal evidence, without filesystem paths or process identity."""

    job_id: str
    phase: str
    device: int | None
    inode: int | None

    def to_public_dict(self) -> dict[str, object]:
        """Return recorded evidence only; neither presence nor completion is inferred."""
        return {
            "job_id": self.job_id,
            "phase": self.phase,
            "device": self.device,
            "inode": self.inode,
        }


@dataclass(frozen=True, slots=True)
class StudioJobPurgeSnapshot:
    """Bounded live journal page; subsequent pages are not a frozen snapshot."""

    purges: tuple[StudioJobPurgeRecord, ...]
    next_after: str | None

    def to_public_dict(self) -> dict[str, object]:
        """Serialize a versioned operator page with a lexical job-ID cursor."""
        return {
            "schema_version": "studio.jobs.purges.v1",
            "purges": [record.to_public_dict() for record in self.purges],
            "next_after": self.next_after,
        }
