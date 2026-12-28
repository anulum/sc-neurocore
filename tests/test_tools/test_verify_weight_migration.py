# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — The command that compares released weights with their originals

"""Start the migration verifier on small checkpoints: an equal pair, and pairs that it refuses."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

pytest.importorskip("torch")

import torch

from sc_neurocore.security.tensor_archive import save_tensor_checkpoint
from tools.host_limits import time_limit
from tools.verify_weight_migration import main

ROOT = Path(__file__).resolve().parents[2]
RECORD = "security/model_weight_migration.json"


def _checkpoint(bias: float = 0.0) -> dict[str, Any]:
    """Return a training record with two tensors."""
    return {
        "net": {"weight": torch.arange(6.0).reshape(2, 3), "bias": torch.full((2,), bias)},
        "loss": [0.5, 0.25],
    }


def _trees(folder: Path, *, released_bias: float = 0.0, **changes: object) -> tuple[Path, Path]:
    """Write an original, its released form and the record of both.

    Parameters
    ----------
    folder : Path
        Where the two trees are written.
    released_bias : float, default=0.0
        Value of the released bias; the original holds zeros.
    **changes : object
        Fields of the record that are written with another value.

    Returns
    -------
    tuple[Path, Path]
        The tree of the original and the tree with the record.
    """
    source, repository = folder / "source", folder / "repository"
    old, new = source / "weights/net.pt", repository / "weights/net.safetensors"
    for path in (old, new, repository / RECORD):
        path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(_checkpoint(), old)
    save_tensor_checkpoint(_checkpoint(released_bias), new)
    row = {
        "path": "weights/net.safetensors",
        "original_path": "weights/net.pt",
        "sha256": hashlib.sha256(new.read_bytes()).hexdigest(),
        "original_sha256": hashlib.sha256(old.read_bytes()).hexdigest(),
        "tensors": 2,
    }
    (repository / RECORD).write_text(json.dumps({"models": [row | changes]}), encoding="utf-8")
    return source, repository


def test_the_documented_command_accepts_an_equal_pair(tmp_path: Path) -> None:
    """The command of the training page ends with 0 and names the tensors it compared."""
    source, repository = _trees(tmp_path)
    paths = [str(ROOT / "src"), str(ROOT), os.environ.get("PYTHONPATH", "")]
    result = subprocess.run(
        [sys.executable, "-m", "tools.verify_weight_migration", str(source)]
        + ["--repository", str(repository)],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))},
        capture_output=True,
        text=True,
        timeout=time_limit(600),
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "weights/net.safetensors: 2 tensors and all metadata match\n"


def test_every_row_of_the_record_is_compared(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A changed tensor in the second row is found after the first row has passed."""
    source, repository = _trees(tmp_path)
    good = json.loads((repository / RECORD).read_bytes())["models"][0]
    changed = repository / "weights/changed.safetensors"
    save_tensor_checkpoint(_checkpoint(1.0), changed)
    digest = hashlib.sha256(changed.read_bytes()).hexdigest()
    rows = [good, good | {"path": "weights/changed.safetensors", "sha256": digest}]
    (repository / RECORD).write_text(json.dumps({"models": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match=r"tensor differs at weights/changed.safetensors.net.bias"):
        main([str(source), "--repository", str(repository)])
    assert capsys.readouterr().out == "weights/net.safetensors: 2 tensors and all metadata match\n"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"released_bias": -0.0}, "tensor differs at weights/net.safetensors.net.bias"),
        ({"tensors": 3}, "wrong tensor count for weights/net.safetensors"),
        ({"original_sha256": "0" * 64}, "SHA-256 mismatch for checkpoint: net.pt"),
        ({"sha256": "0" * 64}, "SHA-256 mismatch for checkpoint: net.safetensors"),
        ({"original_path": "weights/gone.pt"}, "does not exist: .*source/weights/gone.pt"),
    ],
)
def test_a_pair_that_the_record_does_not_describe_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, Any], message: str
) -> None:
    """A changed tensor, count, digest or path stops the command without a line of success."""
    source, repository = _trees(tmp_path, **changes)
    with pytest.raises(ValueError, match=message):
        main([str(source), "--repository", str(repository)])
    assert capsys.readouterr().out == ""


def test_a_record_without_a_checkpoint_is_refused(tmp_path: Path) -> None:
    """A run that has compared nothing does not count as a match."""
    source, repository = _trees(tmp_path)
    (repository / RECORD).write_text(json.dumps({"models": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="the record names no checkpoint"):
        main([str(source), "--repository", str(repository)])
