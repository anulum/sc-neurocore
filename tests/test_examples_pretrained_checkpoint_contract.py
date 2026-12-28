# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Pretrained example checkpoint trust-boundary tests

"""Load checkpoints with the pretrained example: the shipped file, and files that it refuses."""

from __future__ import annotations

import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType
from typing import Any

import pytest

# torch is an optional extra (`training`, `research`, `full`). This module
# cannot run without it, so it skips rather than failing collection in an
# environment installed with `dev` alone.
pytest.importorskip("torch")

import torch
from safetensors.torch import load_file
from tools.host_limits import time_limit

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = REPO_ROOT / "examples" / "12_load_pretrained_model.py"
SHIPPED = REPO_ROOT / "weights" / "conv_spiking_net_mnist.safetensors"


@pytest.fixture(scope="module")
def example() -> ModuleType:
    """Return the example as a module; its file name is no Python identifier."""
    spec = importlib.util.spec_from_file_location("scn_pretrained_example", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _digest(path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_shipped_checkpoint_loads_without_pickled_objects(example: ModuleType) -> None:
    """The file holds tensors only, and its exported weights are those of its network."""
    content = load_file(SHIPPED)

    model, checkpoint = example.load_pretrained(checkpoint_sha256=_digest(SHIPPED))

    assert not model.training
    assert checkpoint["n_params"] == sum(p.numel() for p in model.parameters())
    assert checkpoint["best_accuracy"] == 0.9891
    exported = [layer["weight"] for layer in model.to_sc_weights()]
    assert len(checkpoint["sc_weights"]) == len(exported) == 4
    for index, (stored, weight) in enumerate(zip(checkpoint["sc_weights"], exported, strict=True)):
        assert torch.equal(content[f"sc_weights.{index}"], stored)
        assert torch.equal(stored, weight)


@pytest.mark.parametrize("bad_digest", ["", "abc123", "g" * 64, "F" * 63])
def test_a_digest_of_another_form_is_refused(example: ModuleType, bad_digest: str) -> None:
    """A digest has exactly 64 hexadecimal characters."""
    with pytest.raises(ValueError, match="checkpoint_sha256 must be exactly 64 hexadecimal"):
        example.load_pretrained(checkpoint_sha256=bad_digest)


def test_a_folder_without_a_checkpoint_is_refused(example: ModuleType, tmp_path: Path) -> None:
    """The message names the tool that trains the checkpoint."""
    with pytest.raises(FileNotFoundError, match="python tools/train_pretrained_mnist.py"):
        example.load_pretrained(tmp_path, checkpoint_sha256="0" * 64)


_VALID: dict[str, Any] = {
    "model_state_dict": {"layer.weight": torch.zeros(1)},
    "best_accuracy": 0.5,
    "n_params": 1,
    "sc_weights": [torch.zeros(1)],
}


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (None, "checkpoint payload must be a dictionary"),
        ({"best_accuracy": 0.97}, "'model_state_dict'. must be a non-empty dictionary"),
        ({**_VALID, "model_state_dict": {}}, "'model_state_dict'. must be a non-empty dictionary"),
        ({**_VALID, "best_accuracy": "not-a-number"}, "'best_accuracy'. must be numeric"),
        ({**_VALID, "best_accuracy": float("nan")}, "'best_accuracy'. must be finite"),
        ({**_VALID, "best_accuracy": -0.1}, r"'best_accuracy'. must be within \[0, 1\]"),
        ({**_VALID, "best_accuracy": 1.1}, r"'best_accuracy'. must be within \[0, 1\]"),
        ({**_VALID, "n_params": None}, "'n_params'. must be a positive integer"),
        ({**_VALID, "n_params": 0}, "'n_params'. must be a positive integer"),
        ({**_VALID, "sc_weights": "bad"}, "'sc_weights'. must be a list"),
        ({**_VALID, "sc_weights": [torch.zeros(1), 3]}, r"'sc_weights'.\[1\] must be a torch"),
    ],
)
def test_a_checkpoint_with_other_content_is_refused(
    example: ModuleType, payload: object, message: str
) -> None:
    """Each entry that the example reads is checked before a network is built."""
    with pytest.raises(ValueError, match=message):
        example.model_from_checkpoint(payload)


def test_the_command_line_requires_the_digest(tmp_path: Path) -> None:
    """Without the digest the example ends before it reads a file."""
    path = os.pathsep.join(
        [str(REPO_ROOT / "src"), str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]
    )
    result = subprocess.run(
        [sys.executable, str(MODULE_PATH)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": path.rstrip(os.pathsep)},
        capture_output=True,
        text=True,
        timeout=time_limit(15),
        check=False,
    )

    assert result.returncode == 2
    assert "--checkpoint-sha256" in result.stderr


def test_an_interpreter_without_torch_is_told_what_to_install(tmp_path: Path) -> None:
    """Without the site packages the example ends with the command that installs them."""
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(MODULE_PATH), "--checkpoint-sha256", "0" * 64],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=time_limit(60),
        check=False,
    )

    assert result.returncode == 1
    assert result.stderr == "pip install sc-neurocore[training] torchvision\n"
