# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio project save manifests

"""Path-free save manifests for SC-NeuroCore Studio projects."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, TypeAlias

from sc_neurocore.refusals import AuthoredRefusal
from sc_neurocore.studio.evidence_classification import (
    StudioEvidenceClassification,
    StudioEvidenceStatus,
    validate_studio_evidence_classification,
    validate_studio_evidence_status,
)

STUDIO_PROJECT_SAVE_SCHEMA_VERSION = "studio.project-save.v1"

JsonScalar: TypeAlias = str | int | float | bool | None
JsonValue: TypeAlias = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


@dataclass(frozen=True, slots=True)
class StudioProjectSaveManifest:
    """Path-free metadata returned after persisting a Studio project.

    Attributes
    ----------
    name : str
        Sanitized project name.
    saved_at : float
        Unix timestamp stored in the project payload.
    version : str
        Studio project payload version.
    state_sha256 : str
        SHA-256 digest of the canonical project state JSON.
    project_sha256 : str
        SHA-256 digest of the canonical full project payload JSON.
    evidence_classification : StudioEvidenceClassification, default="project_workspace"
        Stable evidence lane label for saved project workspaces.
    status : StudioEvidenceStatus, default="completed"
        Terminal status for this project-save evidence object.
    """

    name: str
    saved_at: float
    version: str
    state_sha256: str
    project_sha256: str
    evidence_classification: StudioEvidenceClassification = "project_workspace"
    status: StudioEvidenceStatus = "completed"

    def to_public_dict(self) -> dict[str, JsonValue]:
        """Return the public, path-free project save response."""
        return {
            "evidence_classification": validate_studio_evidence_classification(
                self.evidence_classification
            ),
            "name": self.name,
            "project_sha256": self.project_sha256,
            "saved_at": self.saved_at,
            "schema_version": STUDIO_PROJECT_SAVE_SCHEMA_VERSION,
            "state_sha256": self.state_sha256,
            "status": validate_studio_evidence_status(self.status),
            "version": self.version,
        }


def build_project_save_manifest(
    *,
    name: str,
    saved_at: float,
    version: str,
    state: Mapping[str, Any],
    project_payload: Mapping[str, Any],
) -> StudioProjectSaveManifest:
    """Build digest-backed metadata for a persisted Studio project.

    Parameters
    ----------
    name : str
        Sanitized project name.
    saved_at : float
        Unix timestamp stored in the project payload.
    version : str
        Studio project payload version.
    state : Mapping[str, Any]
        Project state object persisted under ``state``.
    project_payload : Mapping[str, Any]
        Full persisted project payload.

    Returns
    -------
    StudioProjectSaveManifest
        Path-free metadata suitable for API responses, logs, and evidence
        manifests.

    Notes
    -----
    A called function raises ``ValueError`` if the state or payload cannot be encoded as portable
    JSON.
    """
    return StudioProjectSaveManifest(
        name=name,
        saved_at=saved_at,
        version=version,
        state_sha256=_sha256_json(state),
        project_sha256=_sha256_json(project_payload),
    )


def dump_project_payload(payload: Mapping[str, Any]) -> str:
    """Return the durable JSON representation for a saved project payload.

    The writer keeps the human-readable indentation used by existing Studio
    project files, while rejecting non-standard JSON values such as NaN and
    Infinity so saved projects remain portable across runtimes.
    """
    try:
        return json.dumps(payload, indent=2, default=str, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise AuthoredRefusal("Project payload must be portable JSON.") from exc


def _sha256_json(payload: Mapping[str, Any]) -> str:
    """Return a stable SHA-256 digest over canonical JSON."""
    try:
        encoded = json.dumps(
            payload,
            allow_nan=False,
            default=str,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise AuthoredRefusal("Project payload must be portable JSON.") from exc
    return hashlib.sha256(encoded).hexdigest()
