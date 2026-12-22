# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio Spike Log inspection

"""Return bounded Spike Log inspection after native and detached verification."""

from __future__ import annotations

from abc import abstractmethod
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Annotated, Protocol, cast

from pydantic import BaseModel, Field, ValidationError

from sc_neurocore.studio.platform.jobs_models import StudioJobRefused
from sc_neurocore.studio.platform.jobs_worker_refusals import (
    SPIKE_LOG_UNAVAILABLE,
    SPIKE_LOG_WIRE_FAILED,
    SpikeLogWireRefused,
)
from sc_neurocore.studio.recording_request import SourceDeclaration
from sc_neurocore.studio.spike_log_evidence import _load_verifier, verify_detached_recording

_MAX_MEMBER_BYTES = 4 << 20
_MAX_INDEX_BYTES = 32 << 20
_MAX_PAYLOAD_BYTES = 2 << 20
_MAX_CHUNKS = 250_000
_MAX_EVENTS = (1 << 64) - 1


class _Inspection(Protocol):
    """Integrity observations supplied by the installed reader."""

    @property
    @abstractmethod
    def byte_length(self) -> int:
        """Return the length of the consumed raw stream."""

    @property
    @abstractmethod
    def event_count(self) -> int:
        """Return the checked total of declared timed events."""

    @property
    @abstractmethod
    def chunk_count(self) -> int:
        """Return the checked number of chunks."""

    @property
    @abstractmethod
    def raw_digest(self) -> str:
        """Return the digest of the consumed raw stream."""

    @property
    @abstractmethod
    def index_digest(self) -> str:
        """Return the computed index identity."""

    @property
    @abstractmethod
    def chain_root(self) -> str:
        """Return the computed ordered chain root."""

    @property
    @abstractmethod
    def header(self) -> bytes:
        """Return the original header as bounded canonical bytes."""


class _Reader(Protocol):
    """Call surface of the supported installed Spike Log wire reader."""

    @abstractmethod
    def inspect_wire(
        self, path: Path, *, scratch: Path, limits: object, budget: object
    ) -> _Inspection:
        """Read and check the complete on-wire container."""

    @abstractmethod
    def WireLimits(
        self,
        *,
        max_output_bytes: int,
        max_index_bytes: int,
        max_payload_bytes: int,
        max_chunks: int,
        max_events: int,
    ) -> object:
        """Build the reader's opaque per-stream bounds."""


class _Toolkit(Protocol):
    """Call surface for the canonical JSON reader's Toolkit dependency."""

    EmtError: type[Exception]

    @abstractmethod
    def Limits(
        self,
        *,
        max_json_bytes: int,
        max_blob_bytes: int,
        max_total_reference_bytes: int,
        max_reference_count: int,
        max_graph_depth: int,
        max_json_depth: int,
    ) -> object:
        """Build the reader's opaque JSON and reference bounds."""


class _DeclaredTimebase(BaseModel):
    """Project the bounded operator-facing fields of the declared timescale."""

    origin_ticks: Annotated[str, Field(pattern=r"^(0|-?[1-9][0-9]*)$", max_length=256)]
    ticks_per_second: Annotated[str, Field(pattern=r"^[1-9][0-9]*$", max_length=256)]
    source_unit: Annotated[str, Field(min_length=1, max_length=128)]


class _DeclaredReference(BaseModel):
    """Project only the declared digest of an unresolved header reference."""

    digest: Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]


class _DeclaredHeader(BaseModel):
    """Read declared metadata independently of the wire integrity observations."""

    capture_lane: Annotated[str, Field(min_length=1, max_length=64)]
    declared_order: Annotated[str, Field(min_length=1, max_length=64)]
    timebase: _DeclaredTimebase
    run_plan_ref: _DeclaredReference | None = None
    capture_provenance_ref: _DeclaredReference | None = None


@lru_cache(maxsize=1)
def _load_reader() -> tuple[_Reader, _Toolkit] | None:
    """Probe the actual optional installation once per Studio process."""
    try:
        reader = import_module("spike_log.container.reader")
        toolkit = import_module("evidence_manifest_toolkit")
    except (ImportError, OSError):
        return None
    if not all(
        callable(getattr(module, name, None))
        for module, name in (
            (reader, "inspect_wire"),
            (reader, "WireLimits"),
            (toolkit, "Limits"),
            (toolkit, "EmtError"),
        )
    ):
        return None
    return cast(_Reader, reader), cast(_Toolkit, toolkit)


def spike_log_available() -> bool:
    """Report whether installed inputs support native and detached verification."""
    return _load_reader() is not None and _load_verifier() is not None


def _declared_header(header: bytes) -> dict[str, object] | None:
    """Expose only bounded recognised fields while keeping wire scope intact."""
    try:
        declared = _DeclaredHeader.model_validate_json(header, strict=True)
    except ValidationError:
        return None
    return declared.model_dump(mode="json")


def inspect_spike_log(
    source: Path, *, scratch: Path, declaration: SourceDeclaration
) -> dict[str, object]:
    """Return the admitted original in its verified unsigned reproduction scope."""
    installed = _load_reader()
    if installed is None:
        raise StudioJobRefused(SPIKE_LOG_UNAVAILABLE)
    reader, toolkit = installed
    member_bytes = min(declaration.size, _MAX_MEMBER_BYTES)
    limits = toolkit.Limits(
        max_json_bytes=member_bytes,
        max_blob_bytes=member_bytes,
        max_total_reference_bytes=member_bytes,
        max_reference_count=1,
        max_graph_depth=1,
        max_json_depth=64,
    )
    budget = reader.WireLimits(
        max_output_bytes=declaration.size,
        max_index_bytes=max(2, min(declaration.size, _MAX_INDEX_BYTES)),
        max_payload_bytes=min(declaration.size, _MAX_PAYLOAD_BYTES),
        max_chunks=_MAX_CHUNKS,
        max_events=_MAX_EVENTS,
    )
    try:
        inspected = reader.inspect_wire(source, scratch=scratch, limits=limits, budget=budget)
    except (ValueError, OSError, toolkit.EmtError) as exc:
        offset = getattr(exc, "offset", None)
        if type(offset) is int and 0 <= offset <= declaration.size:
            raise SpikeLogWireRefused(offset) from exc
        raise StudioJobRefused(SPIKE_LOG_WIRE_FAILED) from exc
    if (
        inspected.byte_length != declaration.size
        or inspected.raw_digest != f"sha256:{declaration.sha256}"
    ):
        raise StudioJobRefused("Recording seed identity does not match its admission.")
    verification = verify_detached_recording(
        source, scratch=scratch, declaration=declaration, toolkit_error=toolkit.EmtError
    )
    return {
        "scope": "common",
        "verification": verification,
        "raw_digest": inspected.raw_digest,
        "event_count": str(inspected.event_count),
        "chunk_count": str(inspected.chunk_count),
        "index_digest": inspected.index_digest,
        "chain_root": inspected.chain_root,
        "declared_header": _declared_header(inspected.header),
    }
