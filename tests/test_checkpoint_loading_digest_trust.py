# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Trusted checkpoint digest contracts

"""Load checkpoints by the digest a caller trusts, and only what is data."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sc_neurocore.security.checkpoint_loading import (
    CheckpointContentError,
    CheckpointTrustError,
    safe_load_checkpoint,
    safe_load_legacy_checkpoint,
)


class MakesAFolder:
    """An object that makes a folder when it is read back.

    Parameters
    ----------
    folder : Path
        The folder that reading makes.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = folder

    def __reduce__(self) -> tuple[Callable[[str], None], tuple[str]]:
        """Return the call that a pickle runs in place of the object."""
        return os.mkdir, (str(self.folder),)


def test_safe_load_checkpoint_rejects_unregistered_digest(tmp_path: Path) -> None:
    """A file without a trusted digest is not read."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)

    with pytest.raises(CheckpointTrustError, match="No trusted SHA-256"):
        safe_load_checkpoint(checkpoint, trusted_sha256={})


def test_safe_load_checkpoint_rejects_mismatched_digest(tmp_path: Path) -> None:
    """A file with another digest is not read."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)

    with pytest.raises(CheckpointTrustError, match="SHA-256 mismatch"):
        safe_load_checkpoint(checkpoint, trusted_sha256={checkpoint.name: "0" * 64})


@pytest.mark.parametrize("bad_digest", ["abc123", "g" * 64, " " * 64])
def test_safe_load_checkpoint_rejects_invalid_trusted_digest_format(
    tmp_path: Path, bad_digest: str
) -> None:
    """Text that is no SHA-256 digest is refused before the file is read."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    with pytest.raises(CheckpointTrustError, match="Invalid trusted SHA-256 digest format"):
        safe_load_checkpoint(checkpoint, trusted_sha256={checkpoint.name: bad_digest})


def test_safe_load_checkpoint_rejects_empty_trusted_key(tmp_path: Path) -> None:
    """A digest that belongs to no name is refused."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with pytest.raises(CheckpointTrustError, match="keys must be non-empty strings"):
        safe_load_checkpoint(checkpoint, trusted_sha256={"": digest})


def test_safe_load_checkpoint_runs_no_code_of_a_trusted_file(tmp_path: Path) -> None:
    """A matching digest is no reason to run what a file holds; the legacy loader does that."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": MakesAFolder(tmp_path / "made")}, checkpoint)
    trusted = {checkpoint.name: hashlib.sha256(checkpoint.read_bytes()).hexdigest()}

    with pytest.raises(CheckpointContentError, match="cannot be loaded as plain tensors on cpu"):
        safe_load_checkpoint(checkpoint, trusted_sha256=trusted)
    assert not (tmp_path / "made").exists()

    safe_load_legacy_checkpoint(checkpoint, trusted_sha256=trusted)
    assert (tmp_path / "made").is_dir()


def test_safe_load_checkpoint_keeps_the_reason_of_pytorch(tmp_path: Path) -> None:
    """A device that does not exist is told by the cause, not taken for a damaged file."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    trusted = {checkpoint.name: hashlib.sha256(checkpoint.read_bytes()).hexdigest()}
    assert safe_load_checkpoint(checkpoint, trusted_sha256=trusted, map_location="meta")
    with pytest.raises(CheckpointContentError, match="plain tensors on no-device") as refusal:
        safe_load_checkpoint(checkpoint, trusted_sha256=trusted, map_location="no-device")
    assert "no-device" in str(refusal.value.__cause__)


def test_safe_load_checkpoint_accepts_consistent_name_and_path_digests(tmp_path: Path) -> None:
    """The same digest may be given by name and by path."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    loaded = safe_load_checkpoint(
        checkpoint,
        trusted_sha256={checkpoint.name: digest, str(checkpoint.resolve()): digest},
        map_location="cpu",
    )
    assert isinstance(loaded, dict)
    assert torch.equal(loaded["weight"], torch.tensor([1.0]))


def test_safe_load_checkpoint_rejects_conflicting_name_and_path_digests(tmp_path: Path) -> None:
    """Two digests of one file leave none to trust."""
    checkpoint = tmp_path / "weights.pt"
    torch.save({"weight": torch.tensor([1.0])}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with pytest.raises(CheckpointTrustError, match="Conflicting trusted SHA-256 digests"):
        safe_load_checkpoint(
            checkpoint,
            trusted_sha256={checkpoint.name: digest, str(checkpoint.resolve()): "0" * 64},
            map_location="cpu",
        )
