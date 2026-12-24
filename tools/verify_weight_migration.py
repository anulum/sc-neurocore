# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Verify a historical checkpoint against its released tensors

"""Compare the eight trusted source checkpoints with their Safetensors replacements."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

import torch

from sc_neurocore.security.checkpoint_loading import safe_load_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def compare_weights(original: object, current: object, name: str) -> int:
    """Return the tensor count or raise at the first changed tensor or metadata field."""
    if isinstance(original, torch.Tensor):
        if (
            not isinstance(current, torch.Tensor)
            or original.dtype != current.dtype
            or original.shape != current.shape
            or original.numpy().tobytes() != current.numpy().tobytes()
        ):
            raise ValueError(f"tensor differs at {name}")
        return 1
    if isinstance(original, dict):
        if not isinstance(current, dict) or list(original) != list(current):
            raise ValueError(f"mapping differs at {name}")
        if getattr(original, "_metadata", None) != getattr(current, "_metadata", None):
            raise ValueError(f"module versions differ at {name}")
        return sum(compare_weights(v, current[k], f"{name}.{k}") for k, v in original.items())
    if isinstance(original, list):
        if not isinstance(current, list) or len(original) != len(current):
            raise ValueError(f"list differs at {name}")
        return sum(compare_weights(v, current[i], f"{name}[{i}]") for i, v in enumerate(original))
    if type(original) is not type(current) or original != current:
        raise ValueError(f"training metadata differs at {name}")
    return 0


def main(argv: Sequence[str] | None = None) -> None:
    """Compare every recorded checkpoint with its original and print the number of tensors.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command line without the program name; ``sys.argv`` when left out.

    Raises
    ------
    ValueError
        If the record names no checkpoint, or a checkpoint holds another number of tensors than
        its record says.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Extracted tree of the recorded source revision")
    parser.add_argument(
        "--repository",
        type=Path,
        default=ROOT,
        help="Tree with security/model_weight_migration.json and the current weights",
    )
    args = parser.parse_args(argv)
    record = json.loads((args.repository / "security/model_weight_migration.json").read_bytes())
    if not record["models"]:
        raise ValueError("the record names no checkpoint")
    for row in record["models"]:
        path = Path(row["path"])
        old = args.source / row["original_path"]
        before = safe_load_checkpoint(old, trusted_sha256={old.name: row["original_sha256"]})
        after = safe_load_checkpoint(
            args.repository / path, trusted_sha256={path.name: row["sha256"]}
        )
        count = compare_weights(before, after, str(path))
        if count != row["tensors"]:
            raise ValueError(f"wrong tensor count for {path}")
        print(f"{path}: {count} tensors and all metadata match")


if __name__ == "__main__":
    main()
