# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Trusted legacy checkpoint digest contracts

"""Load trusted records of earlier releases, whose metadata needs pickle."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from sc_neurocore.security.checkpoint_loading import (
    CheckpointContentError,
    CheckpointTrustError,
    safe_load_checkpoint,
    safe_load_legacy_checkpoint,
)


def test_safe_load_legacy_checkpoint_requires_explicit_digest(tmp_path: Path) -> None:
    """A record without a trusted digest is not read."""
    checkpoint = tmp_path / "metadata.pth"
    torch.save({"net": {"weight": torch.tensor([1.0])}, "acc": 75.0}, checkpoint)

    with pytest.raises(CheckpointTrustError, match="No trusted SHA-256"):
        safe_load_legacy_checkpoint(checkpoint, trusted_sha256={})


def test_safe_load_legacy_checkpoint_reads_metadata_that_is_no_tensor(tmp_path: Path) -> None:
    """A record with an object of the standard library loads here and is refused as plain data."""
    checkpoint = tmp_path / "metadata.pth"
    record = {"net": {"weight": torch.tensor([3.0])}, "acc": 75.0, "source": Path("runs/7")}
    torch.save(record, checkpoint)
    trusted = {checkpoint.name: hashlib.sha256(checkpoint.read_bytes()).hexdigest()}

    loaded = safe_load_legacy_checkpoint(checkpoint, trusted_sha256=trusted, map_location="cpu")

    assert loaded == record
    with pytest.raises(CheckpointContentError):
        safe_load_checkpoint(checkpoint, trusted_sha256=trusted)


def test_safe_load_legacy_checkpoint_rejects_conflicting_name_and_path_digests(
    tmp_path: Path,
) -> None:
    """Two digests of one record leave none to trust."""
    checkpoint = tmp_path / "metadata.pth"
    torch.save({"net": {"weight": torch.tensor([1.0])}, "acc": 75.0}, checkpoint)
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    with pytest.raises(CheckpointTrustError, match="Conflicting trusted SHA-256 digests"):
        safe_load_legacy_checkpoint(
            checkpoint,
            trusted_sha256={checkpoint.name: digest, str(checkpoint.resolve()): "0" * 64},
            map_location="cpu",
        )


def test_safe_load_legacy_checkpoint_rejects_invalid_trusted_digest_format(tmp_path: Path) -> None:
    """Text that is no SHA-256 digest is refused."""
    checkpoint = tmp_path / "metadata.pth"
    torch.save({"net": {"weight": torch.tensor([1.0])}, "acc": 75.0}, checkpoint)
    with pytest.raises(CheckpointTrustError, match="Invalid trusted SHA-256 digest format"):
        safe_load_legacy_checkpoint(checkpoint, trusted_sha256={checkpoint.name: "bad"})


def test_safe_load_legacy_checkpoint_rejects_digest_mismatch(tmp_path: Path) -> None:
    """A record with another digest is not read."""
    checkpoint = tmp_path / "metadata.pth"
    torch.save({"net": {"weight": torch.tensor([1.0])}, "acc": 75.0}, checkpoint)
    with pytest.raises(CheckpointTrustError, match="SHA-256 mismatch"):
        safe_load_legacy_checkpoint(checkpoint, trusted_sha256={checkpoint.name: "0" * 64})
