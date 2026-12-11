# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio Spike Log evidence input

"""Stage only the detached Spike Log objects named by an operator-owned catalogue."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Annotated, Final, cast

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from typing_extensions import Self

ROOT_ENV: Final = "SC_NEUROCORE_STUDIO_SPIKE_LOG_ROOT"
DIGEST_ENV: Final = "SC_NEUROCORE_STUDIO_SPIKE_LOG_CATALOGUE_SHA256"
BYTES_ENV: Final = "SC_NEUROCORE_STUDIO_SPIKE_LOG_CLOSURE_MAX_BYTES"
_OBJECT_COUNT_MAX: Final = 4096
_CONTROL_MAX: Final = 8 << 20
_COPY_CHUNK: Final = 64 << 10
_Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
_ByteCount = Annotated[int, Field(gt=0, le=1 << 30)]
_CATALOGUE: TypeAdapter[dict[_Sha256, _Sha256]] = TypeAdapter(dict[_Sha256, _Sha256])


class SpikeLogWorkerConfiguration(BaseModel):
    """Select the approved catalogue identity and the per-recording closure budget."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    root: Path
    catalogue_sha256: _Sha256
    closure_max_bytes: _ByteCount

    @model_validator(mode="after")
    def validate_root(self) -> Self:
        """Require an existing absolute normalised directory planned for worker reads."""
        if not self.root.is_absolute() or self.root.resolve(strict=True) != self.root:
            raise ValueError("Spike Log evidence root must be absolute and canonical")
        if not self.root.is_dir():
            raise ValueError("Spike Log evidence root is unavailable")
        return self

    def environment(self) -> dict[str, str]:
        """Build only the declared inputs for the worker's fixed bootstrap."""
        return {
            ROOT_ENV: str(self.root),
            DIGEST_ENV: self.catalogue_sha256,
            BYTES_ENV: str(self.closure_max_bytes),
        }


class _Controls(BaseModel):
    """Bind the original bytes of each independently selected verification input."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    manifest: _Sha256
    selection: _Sha256
    registry: _Sha256
    declaration: _Sha256
    limits: _Sha256
    wire_limits: _Sha256
    aedat2: _Sha256 | None = None
    aedat31: _Sha256 | None = None
    tabular_dvs: _Sha256 | None = None
    aedat4: _Sha256 | None = None
    nmnist: _Sha256 | None = None
    prophesee_raw: _Sha256 | None = None
    prophesee_hdf5: _Sha256 | None = None


class _Closure(BaseModel):
    """Name the complete digest-addressed resolver inventory for one source."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    controls: _Controls
    objects: Annotated[dict[_Sha256, _Sha256], Field(min_length=1, max_length=_OBJECT_COUNT_MAX)]


def authority_from_environment(environment: Mapping[str, str]) -> SpikeLogWorkerConfiguration:
    """Read the closed operator input without consulting the submitted request."""
    return SpikeLogWorkerConfiguration(
        root=Path(environment[ROOT_ENV]),
        catalogue_sha256=environment[DIGEST_ENV],
        closure_max_bytes=int(environment[BYTES_ENV]),
    )


def _unique_pairs(fields: list[tuple[str, object]]) -> dict[str, object]:
    """Reject a duplicate member rather than selecting by JSON member order."""
    decoded = dict(fields)
    if len(decoded) != len(fields):
        raise ValueError("duplicate Spike Log evidence field")
    return decoded


def _json(data: bytes) -> object:
    """Decode selected exact bytes with duplicate detection."""
    try:
        return cast(object, json.loads(data, object_pairs_hook=_unique_pairs))
    except (UnicodeError, RecursionError) as error:
        raise ValueError("invalid Spike Log evidence JSON") from error


@contextmanager
def _directory(name: str | Path, *, parent: int | None = None) -> Iterator[int]:
    """Open an exact directory without following its final component."""
    handle = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield handle
    finally:
        os.close(handle)


@contextmanager
def _regular(parent: int, name: str) -> Iterator[IO[bytes]]:
    """Open a bounded regular object without following a link or blocking on a FIFO."""
    handle = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
    try:
        if not stat.S_ISREG(os.fstat(handle).st_mode):
            raise ValueError("Spike Log evidence input must be a regular file")
        with os.fdopen(handle, "rb", closefd=False) as source:
            yield source
    finally:
        os.close(handle)


def _control(parent: int, name: str, expected: str, limit: int) -> bytes:
    """Read a complete selected control file under both its byte and identity bounds."""
    with _regular(parent, name) as source:
        data = source.read(min(limit, _CONTROL_MAX) + 1)
    if len(data) > min(limit, _CONTROL_MAX) or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Spike Log evidence control differs from the selected reference")
    return data


def _read_catalogue(
    root: int, authority: SpikeLogWorkerConfiguration
) -> tuple[dict[str, str], int]:
    """Check the exact catalogue file and return its admitted entries and byte use."""
    data = _control(root, "catalogue.json", authority.catalogue_sha256, authority.closure_max_bytes)
    return _CATALOGUE.validate_python(_json(data), strict=True), len(data)


def _require_safe_file_acquisition() -> None:
    """Require the same no-follow support for checking and staging the catalogue."""
    if not all(hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW", "O_NONBLOCK")):
        raise ValueError("Spike Log detached evidence requires no-follow file acquisition")


def check_spike_log_catalogue(authority: SpikeLogWorkerConfiguration) -> None:
    """Check the configured catalogue from the compute role before starting the launcher.

    Parameters
    ----------
    authority : SpikeLogWorkerConfiguration
        Operator-selected directory, catalogue identity and byte ceiling.

    Raises
    ------
    ValueError
        The catalogue exceeds its budget or fails identity or schema admission.
    OSError
        The configured directory or file cannot be read under this identity.
    """
    _require_safe_file_acquisition()
    with _directory(authority.root) as root:
        _read_catalogue(root, authority)


def _stage_object(parent: int, digest: str, expected: str, target: Path, limit: int) -> int:
    """Copy one complete digest-addressed object without widening the remaining budget."""
    measured = hashlib.sha256()
    size = 0
    with _regular(parent, digest) as source, target.open("xb") as output:
        while chunk := source.read(min(limit - size + 1, _COPY_CHUNK)):
            size += len(chunk)
            if size > limit:
                raise ValueError("Spike Log evidence closure exceeds its byte limit")
            measured.update(chunk)
            output.write(chunk)
    if measured.hexdigest() != expected:
        raise ValueError("Spike Log evidence object differs from its selected digest")
    return size


@contextmanager
def stage_spike_log_evidence(
    authority: SpikeLogWorkerConfiguration, *, raw_sha256: str, scratch: Path
) -> Iterator[Path]:
    """Stage a private verified copy of the exact controls and resolver originals.

    The catalogue's independently configured digest identifies the index.
    The selected entry binds the closure descriptor and each listed file.
    Verification can write to the staged copy.

    Parameters
    ----------
    authority : SpikeLogWorkerConfiguration
        Operator-selected catalogue location, hash and aggregate byte limit.
    raw_sha256 : str
        SHA-256 of the admitted recording used to select the catalogue entry.
    scratch : Path
        Worker-owned directory under which the copy is created.

    Yields
    ------
    Path
        Verified temporary closure directory, removed when the caller exits.

    Raises
    ------
    ValueError
        The current platform, file types, identities, sizes or catalogue
        structure fail admission.
    OSError
        A selected file is unavailable or private staging cannot be written.
    """
    _require_safe_file_acquisition()
    with (
        _directory(authority.root) as root,
        TemporaryDirectory(dir=scratch) as directory,
    ):
        private = Path(directory)
        lookup, index_bytes = _read_catalogue(root, authority)
        selected = lookup.get(raw_sha256)
        if selected is None:
            raise ValueError("Spike Log evidence for the admitted recording is unavailable")
        remaining = authority.closure_max_bytes - index_bytes
        with _directory(raw_sha256, parent=root) as entry:
            descriptor = _control(entry, "closure.json", selected, remaining)
            closure = _Closure.model_validate_json(descriptor, strict=True)
            _json(descriptor)
            remaining -= len(descriptor)
            for key, digest in closure.controls.model_dump(exclude_none=True).items():
                name = key + ".json"
                data = _control(entry, name, digest, remaining)
                (private / name).write_bytes(data)
                remaining -= len(data)
            objects = private / "objects"
            objects.mkdir()
            with _directory("objects", parent=entry) as original:
                for digest, raw_digest in closure.objects.items():
                    remaining -= _stage_object(
                        original, digest, raw_digest, objects / digest, remaining
                    )
        yield private
