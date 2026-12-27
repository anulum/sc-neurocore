# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Trusted checkpoint loading helpers

"""SHA-256-gated checkpoint loading helpers for trusted artefacts.

This module separates the safe tensor/state-dict path, which uses
``torch.load(..., weights_only=True)``, from the legacy metadata path that still
requires pickle after an explicit digest match. Callers must provide the trusted
digest map instead of accepting arbitrary downloaded checkpoints.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import io
import os
from pathlib import Path
import re
import stat
from typing import Any, Mapping

import torch


class CheckpointTrustError(ValueError):
    """Raised when a checkpoint is not present in the trusted digest set."""


class CheckpointContentError(ValueError):
    """Raised when a trusted PyTorch file cannot be loaded as plain tensors.

    The error of PyTorch is the cause of this one. Its own text explains how to
    load the file with code execution, which this module does not suggest.
    """


_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
DEFAULT_MAX_CHECKPOINT_BYTES = 512 * 1024 * 1024  # 512 MiB


def _validate_trusted_map(trusted_sha256: Mapping[str, str]) -> None:
    if not trusted_sha256:
        return
    for key, digest in trusted_sha256.items():
        if not isinstance(key, str) or not key.strip():
            raise CheckpointTrustError("Trusted checkpoint map keys must be non-empty strings")
        if not isinstance(digest, str) or not _SHA256_RE.fullmatch(digest):
            raise CheckpointTrustError(
                f"Invalid trusted SHA-256 digest format for checkpoint key: {key}"
            )


def _resolve_expected_digest(
    checkpoint_path: Path,
    trusted_sha256: Mapping[str, str],
) -> str:
    by_name = trusted_sha256.get(checkpoint_path.name)
    by_path = trusted_sha256.get(str(checkpoint_path))
    if by_name is not None and by_path is not None and by_name.lower() != by_path.lower():
        raise CheckpointTrustError(
            "Conflicting trusted SHA-256 digests for checkpoint basename and absolute path: "
            f"{checkpoint_path.name}"
        )
    if by_name is not None:
        return by_name
    if by_path is not None:
        return by_path
    raise CheckpointTrustError(
        f"No trusted SHA-256 registered for checkpoint: {checkpoint_path.name}"
    )


def _checkpoint_digest(
    path: Path, *, max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES
) -> tuple[bytes, str]:
    if path.parent.is_symlink():
        raise CheckpointTrustError(f"Checkpoint path must not traverse a symlink: {path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except FileNotFoundError as exc:
        raise CheckpointTrustError(f"Checkpoint path does not exist: {path}") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise CheckpointTrustError(f"Checkpoint path must not be a symlink: {path}") from exc
        raise CheckpointTrustError(f"Unable to open checkpoint path: {path}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CheckpointTrustError(f"Checkpoint path is not a regular file: {path}")
        if st.st_size > max_bytes:
            raise CheckpointTrustError(
                f"Checkpoint exceeds maximum allowed size ({max_bytes} bytes): {path.name}"
            )
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise CheckpointTrustError(
            f"Checkpoint exceeds maximum allowed size ({max_bytes} bytes): {path.name}"
        )
    return data, hashlib.sha256(data).hexdigest()


def _load_verified_bytes(
    path: str | Path,
    *,
    trusted_sha256: Mapping[str, str],
    max_bytes: int,
) -> bytes:
    if type(max_bytes) is not int or max_bytes <= 0:
        raise CheckpointTrustError(f"max_bytes must be a positive integer, got {max_bytes!r}")
    _validate_trusted_map(trusted_sha256)
    raw_path = Path(path).expanduser()
    data, digest = _checkpoint_digest(raw_path, max_bytes=max_bytes)
    checkpoint_path = raw_path.resolve()
    expected = _resolve_expected_digest(checkpoint_path, trusted_sha256)
    if not hmac.compare_digest(digest.lower(), expected.lower()):
        raise CheckpointTrustError(f"SHA-256 mismatch for checkpoint: {checkpoint_path.name}")
    return data


def safe_load_checkpoint(
    path: str | Path,
    *,
    trusted_sha256: Mapping[str, str],
    map_location: str | torch.device = "cpu",
    max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES,
) -> Any:
    """Load a tensor/state-dict checkpoint only after SHA-256 verification.

    The trust map accepts either the file name or the resolved full path as key.
    Safetensors uses the verified bytes directly. Older PyTorch files use ``weights_only=True``.

    Parameters
    ----------
    path : str | Path
        The checkpoint, a ``.safetensors`` archive or a PyTorch file.
    trusted_sha256 : Mapping[str, str]
        SHA-256 digests by file name or resolved path.
    map_location : str | torch.device, default="cpu"
        Device that receives the tensors.
    max_bytes : int, default=DEFAULT_MAX_CHECKPOINT_BYTES
        Largest accepted file size.

    Returns
    -------
    Any
        What the checkpoint holds, usually a mapping of names to tensors.

    Raises
    ------
    CheckpointContentError
        The digest matches, and PyTorch cannot load the file as plain tensors: it
        holds a whole model or other objects, or it is damaged.

    Notes
    -----
    A path, size limit or digest that is not accepted raises
    :class:`CheckpointTrustError` before any content is read.
    """
    data = _load_verified_bytes(path, trusted_sha256=trusted_sha256, max_bytes=max_bytes)
    if Path(path).suffix == ".safetensors":
        from .tensor_archive import decode_tensor_checkpoint

        return decode_tensor_checkpoint(data, map_location)
    try:
        return torch.load(io.BytesIO(data), map_location=map_location, weights_only=True)
    except Exception as error:  # a damaged file fails in seven ways, from KeyError to RuntimeError
        raise CheckpointContentError(
            f"{Path(path).name} cannot be loaded as plain tensors on {map_location}. "
            "Save the model's state_dict() with torch.save()."
        ) from error


def safe_load_legacy_checkpoint(
    path: str | Path,
    *,
    trusted_sha256: Mapping[str, str],
    map_location: str | torch.device = "cpu",
    max_bytes: int = DEFAULT_MAX_CHECKPOINT_BYTES,
) -> Any:
    """Load a metadata checkpoint through pickle only after SHA-256 verification.

    Use this only for legacy internal checkpoints whose dictionaries contain
    non-state-dict metadata and cannot yet be represented by ``weights_only``.
    """
    data = _load_verified_bytes(path, trusted_sha256=trusted_sha256, max_bytes=max_bytes)
    if Path(path).suffix == ".safetensors":
        from .tensor_archive import decode_tensor_checkpoint

        return decode_tensor_checkpoint(data, map_location)
    # Legacy metadata checkpoints require pickle; SHA-256 is verified above.
    return torch.load(  # nosec B614
        io.BytesIO(data), map_location=map_location, weights_only=False
    )
