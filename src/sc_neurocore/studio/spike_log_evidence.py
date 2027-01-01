# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio Spike Log detached verification

"""Verify an authority-selected detached recording closure before returning its scope."""

from __future__ import annotations

from abc import abstractmethod
import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Protocol, cast

from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    SPIKE_LOG_EVIDENCE_REFUSED,
    SPIKE_LOG_UNAVAILABLE,
)
from sc_neurocore.studio.platform.storage_spike_log_worker_configuration import (
    authority_from_environment,
    stage_spike_log_evidence,
)
from sc_neurocore.studio.recording_request import SourceDeclaration


class _ReadBounds(Protocol):
    """Read one explicit Spike Log resource configuration."""

    @abstractmethod
    def read(self, limits: Path, wire: Path, scratch: Path) -> object:
        """Load selected limits without changing the on-disk source."""


class _CommonVerifier(Protocol):
    """Call the installed public Spike Log verification API."""

    Bounds: _ReadBounds
    Rejected: type[Exception]

    @abstractmethod
    def SourceFiles(
        self,
        recording: Path,
        manifest: Path,
        selection: Path,
        registry: Path,
        objects: Path,
        limits: Path,
        declaration: Path,
        verification_request: Path,
    ) -> object:
        """Bind exact installed source inputs in their native type."""

    @abstractmethod
    def verify_recording(
        self, source: object, bounds: object, *, current: bool
    ) -> dict[str, object]:
        """Verify the source through the supported installed route."""


@lru_cache(maxsize=1)
def _load_verifier() -> _CommonVerifier | None:
    """Find the optional library and its actual Toolkit verification route."""
    try:
        verifier = import_module("spike_log.cli.operations")
        self_bound = import_module("evidence_manifest_toolkit.self_bound")
    except (ImportError, OSError):
        return None
    rejection = getattr(verifier, "Rejected", None)
    if not isinstance(rejection, type) or not issubclass(rejection, Exception):
        return None
    if not all(
        callable(getattr(module, name, None))
        for module, name in (
            (getattr(verifier, "Bounds", None), "read"),
            (verifier, "SourceFiles"),
            (verifier, "verify_recording"),
            (self_bound, "verify_self_bound"),
        )
    ):
        return None
    return cast(_CommonVerifier, verifier)


def verify_detached_recording(
    source: Path,
    *,
    scratch: Path,
    declaration: SourceDeclaration,
    toolkit_error: type[Exception],
) -> dict[str, object]:
    """Verify the selected detached Common closure for an admitted upload.

    Parameters
    ----------
    source : Path
        Studio's staged recording, whose raw hash and size must match the upload.
    scratch : Path
        Worker-owned directory for a temporary copy of the selected closure.
    declaration : SourceDeclaration
        The admitted upload identity used to select and check the evidence.
    toolkit_error : type[Exception]
        The optional installed Toolkit's verification error class.

    Returns
    -------
    dict[str, object]
        Unsigned reproduction scope and the verified manifest, registry and policy.

    Raises
    ------
    StudioJobRefused
        The verifier is unavailable or the selected evidence fails verification.
    ValueError
        If the check did not cover the admitted recording, or there is nothing unsigned to check.
    """
    installed = _load_verifier()
    if installed is None:
        raise StudioJobRefused(SPIKE_LOG_UNAVAILABLE)
    try:
        authority = authority_from_environment(os.environ)
        with stage_spike_log_evidence(
            authority, raw_sha256=declaration.sha256, scratch=scratch
        ) as private:
            limits = private / "limits.json"
            bounds = installed.Bounds.read(limits, private / "wire_limits.json", private)
            selected = installed.SourceFiles(
                source,
                private / "manifest.json",
                private / "selection.json",
                private / "registry.json",
                private / "objects",
                limits,
                private / "declaration.json",
                private / "request",
            )
            verified = installed.verify_recording(selected, bounds, current=False)
        recording = verified.get("recording")
        reference = recording.get("reference") if isinstance(recording, dict) else None
        if not isinstance(reference, dict) or (
            reference.get("digest"),
            reference.get("byte_length"),
        ) != (f"sha256:{declaration.sha256}", str(declaration.size)):
            raise ValueError("Spike Log verification did not bind the admitted raw recording")
        report = verified.get("report")
        if not isinstance(report, dict) or (
            report.get("authenticity"),
            report.get("common"),
            report.get("current"),
            report.get("domain"),
        ) != ("unsigned", "eligible", "refused", "not_evaluated"):
            raise ValueError("Spike Log has no eligible unsigned Common scope")
        return {
            key: report[key]
            for key in (
                "authenticity",
                "common",
                "current",
                "domain",
                "manifest",
                "registry",
                "policy",
            )
        }
    except (KeyError, ValueError, OSError, installed.Rejected, toolkit_error) as exc:
        raise StudioJobRefused(SPIKE_LOG_EVIDENCE_REFUSED) from exc
