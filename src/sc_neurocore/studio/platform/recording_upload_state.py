# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio recording upload state

"""Validate recording declarations and describe staged files."""

from __future__ import annotations

from abc import abstractmethod
import re
from dataclasses import dataclass
from typing import BinaryIO, Protocol

from sc_neurocore.studio.platform.recording_limits import RECORDING_KINDS, RecordingKind

_SHA256 = re.compile(r"[0-9a-f]{64}")


class RecordingConflict(ValueError):
    """A request contradicts bytes already reserved, written or sealed."""


class RecordingQuota(ValueError):
    """A recording exceeds the authority's byte or entry allowance."""


@dataclass(frozen=True, slots=True)
class RecordingDeclaration:
    """Identity of the source file as declared before streaming starts."""

    kind: RecordingKind
    size: int
    sha256: str

    def __post_init__(self) -> None:
        """Check the kind, byte count and canonical digest."""
        if self.kind not in RECORDING_KINDS:
            raise ValueError("unsupported recording kind")
        if type(self.size) is not int or self.size <= 0:
            raise ValueError("recording size must be a positive integer")
        if not _SHA256.fullmatch(self.sha256):
            raise ValueError("recording SHA-256 must be lowercase hexadecimal")


@dataclass(frozen=True, slots=True)
class RecordingUpload:
    """Opaque upload ID and its acknowledged write position."""

    upload_id: str
    offset: int
    sealed: bool


@dataclass(slots=True)
class StagedRecording:
    """Authority-owned state for a private file with an active reservation."""

    actor: str
    declaration: RecordingDeclaration
    stream: BinaryIO
    expires_at: float
    offset: int = 0
    sealed: bool = False
    borrowed: bool = False
    visible: bool = True

    def receipt(self, upload_id: str) -> RecordingUpload:
        """Return only data that is safe to send to the authorised uploader."""
        return RecordingUpload(upload_id, self.offset, self.sealed)


class RecordingStaging(Protocol):
    """Actor-scoped staged uploads provided by either Studio storage mode."""

    @abstractmethod
    def open(self, actor: str, declaration: RecordingDeclaration) -> RecordingUpload:
        """Open an upload with an explicitly reserved length."""

    @abstractmethod
    def append(self, actor: str, upload_id: str, offset: int, chunk: bytes) -> RecordingUpload:
        """Write or safely repeat an acknowledged range."""

    @abstractmethod
    def seal(self, actor: str, upload_id: str) -> RecordingUpload:
        """Verify and make the source available for admission."""

    @abstractmethod
    def discard(self, actor: str, upload_id: str) -> None:
        """Release staged bytes and their reservation."""
