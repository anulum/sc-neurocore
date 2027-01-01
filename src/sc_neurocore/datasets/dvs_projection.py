# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verified DVS projection ingestion

"""Read a digest-pinned Bridge projection with the existing dense camera backends."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO, Literal, TypeAlias

import numpy as np
import numpy.typing as npt

from sc_neurocore.accel.dvs_recordings import read_dvs_recording
from sc_neurocore.datasets.dvs_projection_receipt import (
    DvsProjectionBatch,
    DvsProjectionLimits,
    DvsProjectionReceipt,
    verify_projection_receipt,
)

DvsBackend: TypeAlias = Literal["auto", "numpy", "go", "rust", "julia", "mojo"]
DvsMatrix: TypeAlias = npt.NDArray[np.float64]
_COPY_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class DvsProjectionRecording:
    """An operator-pinned projection that admits and decodes each batch on demand."""

    receipt: DvsProjectionReceipt
    directory: Path
    scratch: Path
    backend: DvsBackend

    def batches(self) -> Iterator[DvsMatrix]:
        """Yield ordered, individually verified and decoded camera batches.

        Only one batch is staged at a time. Exhaust the iterator before making
        a whole-recording acceptance decision. Mutations and malformed batches
        raise before the affected batch is yielded.
        """
        previous = 0.0
        for item in self.receipt.files:
            try:
                data = _read_batch(self.directory, self.scratch, item, self.backend)
                previous = _validate_batch(data, item, self.receipt, previous)
            except ValueError as exc:
                raise ValueError(f"{item.path}: {exc}") from exc
            yield data


def open_dvs_projection(
    directory: Path,
    *,
    expected_receipt_digest: str,
    limits: DvsProjectionLimits,
    scratch: Path,
    backend: DvsBackend = "auto",
) -> DvsProjectionRecording:
    """Open Bridge's ordered camera export for bounded SC-NeuroCore replay.

    Select the SHA-256 of the physical projection receipt independently.
    The original Bridge export remains authoritative for upstream signature
    and conversion verification.

    Parameters
    ----------
    directory : Path
        Projection directory published by the verified Bridge command.
    expected_receipt_digest : str
        Raw SHA-256 of projection.json from the trusted producer.
    limits : DvsProjectionLimits
        Bounds for the receipt, all input bytes and an individual file.
    scratch : Path
        Existing private parent for each verified NPY snapshot.
    backend : DvsBackend, default="auto"
        Dense camera backend selected with the standard SC-NeuroCore rules.

    Returns
    -------
    DvsProjectionRecording
        Bound camera metadata and an iterator over verified dense batches.

    Raises
    ------
    ValueError
        Invalid directory, backend, digest, receipt or declared extent.
    OSError
        The selected directory or receipt cannot be opened.
    """
    if not stat.S_ISDIR(directory.lstat().st_mode) or not stat.S_ISDIR(scratch.lstat().st_mode):
        raise ValueError("DVS projection and scratch must be ordinary directories")
    if backend not in ("auto", "numpy", "go", "rust", "julia", "mojo"):
        raise ValueError("unsupported DVS recording backend")
    limit = min(limits.receipt_bytes, limits.total_bytes)
    with _open_regular(directory / "projection.json", maximum_bytes=limit) as stream:
        size = os.fstat(stream.fileno()).st_size
        raw = stream.read(min(size, limit))
        if len(raw) != size or stream.read(1):
            raise ValueError("projection receipt changed during acquisition")
    receipt = verify_projection_receipt(raw, expected_digest=expected_receipt_digest, limits=limits)
    return DvsProjectionRecording(receipt, directory, scratch, backend)


@contextmanager
def _open_regular(path: Path, *, maximum_bytes: int) -> Iterator[BinaryIO]:
    """Open an observed regular file with a bounded size and stable identity."""
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode) or before.st_size > maximum_bytes:
        raise ValueError("expected a bounded regular projection file")
    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, name, 0)
    fd = os.open(path, flags)
    try:
        stream = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with stream:
        current = os.fstat(stream.fileno())
        if not os.path.samestat(before, current) or current.st_size != before.st_size:
            raise ValueError("projection file changed during acquisition")
        yield stream


def _read_batch(
    directory: Path, scratch: Path, item: DvsProjectionBatch, backend: DvsBackend
) -> DvsMatrix:
    """Hash a bounded private snapshot before passing its path to the decoder."""
    with TemporaryDirectory(prefix="dvs-batch-", dir=scratch) as temporary:
        snapshot = Path(temporary) / "batch.npy"
        digest = sha256()
        remaining = item.byte_length
        with (
            _open_regular(directory / item.path, maximum_bytes=remaining) as source,
            snapshot.open("xb") as destination,
        ):
            while remaining:
                block = source.read(min(_COPY_BYTES, remaining))
                if not block:
                    raise ValueError("DVS projection batch is shorter than its pinned extent")
                destination.write(block)
                digest.update(block)
                remaining -= len(block)
            if source.read(1) or "sha256:" + digest.hexdigest() != item.digest:
                raise ValueError("DVS projection batch differs from its pinned raw bytes")
        return read_dvs_recording(snapshot, maximum_bytes=32 * item.records, backend=backend)


def _validate_batch(
    data: DvsMatrix, item: DvsProjectionBatch, receipt: DvsProjectionReceipt, previous: float
) -> float:
    """Check decoded geometry, polarity and continuity across batch boundaries."""
    if data.shape != (item.records, 4) or not np.isfinite(data).all():
        raise ValueError("DVS projection batch has an invalid decoded shape or nonfinite values")
    x, y, polarity, milliseconds = data.T
    symbols = (0.0, 1.0) if receipt.polarity == "zero_one" else (-1.0, 1.0)
    if (
        (x < 0).any()
        or (x >= receipt.width).any()
        or (y < 0).any()
        or (y >= receipt.height).any()
        or (x != np.floor(x)).any()
        or (y != np.floor(y)).any()
        or ((polarity != symbols[0]) & (polarity != symbols[1])).any()
    ):
        raise ValueError("DVS projection batch violates its selected geometry or polarity")
    if milliseconds[0] < previous or (milliseconds[1:] < milliseconds[:-1]).any():
        raise ValueError("DVS projection timestamps decrease within or across batches")
    return float(milliseconds[-1])
