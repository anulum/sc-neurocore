# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (validation) from former test_cli_deploy.py

"""Tests of the CLI deploy command's input checks."""

from __future__ import annotations

import pytest
from pathlib import (
    Path,
)
from tests.cli_deploy_support import (
    _checkpoint_digest,
    _run_checkpoint_deploy,
)
from tests.cli_test_support import (
    run_cli,
)


def test_deploy_without_model_reports_usage(capsys: pytest.CaptureFixture[str]) -> None:
    """Deploy without a model file reports its usage."""
    assert run_cli("deploy") == 1
    assert "deploy requires a model file" in capsys.readouterr().out


def test_deploy_rejects_unsupported_extension(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An unsupported model file format is rejected."""
    model = tmp_path / "model.onnx"
    model.write_bytes(b"\x00")
    assert run_cli("deploy", str(model), "--output", str(tmp_path / "out")) == 1
    assert "unsupported file format" in capsys.readouterr().out


def test_deploy_rejects_non_tensor_state_entry(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A state entry that is not a tensor is rejected."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "bad_state.pt"
    torch.save({"layer.weight": [1, 2, 3]}, checkpoint)

    assert (
        _run_checkpoint_deploy(
            checkpoint,
            tmp_path / "out",
            digest=_checkpoint_digest(checkpoint),
        )
        == 1
    )
    assert "entries must be tensors" in capsys.readouterr().out


def test_deploy_rejects_checkpoint_without_dense_weights(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A checkpoint without 2-D dense weights is rejected."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "conv_only.pt"
    torch.save({"conv.weight": torch.randn(8, 1, 3, 3)}, checkpoint)

    assert (
        _run_checkpoint_deploy(
            checkpoint,
            tmp_path / "out",
            digest=_checkpoint_digest(checkpoint),
        )
        == 1
    )
    assert "does not contain any 2D dense '.weight' tensors" in capsys.readouterr().out


def test_deploy_rejects_non_floating_dense_weight(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dense weight that is not floating point is rejected."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "int_dense.pt"
    torch.save({"layer.weight": torch.ones(4, 4, dtype=torch.int64)}, checkpoint)

    assert (
        _run_checkpoint_deploy(
            checkpoint,
            tmp_path / "out",
            digest=_checkpoint_digest(checkpoint),
        )
        == 1
    )
    assert "must use floating-point dtype" in capsys.readouterr().out


def test_deploy_rejects_empty_dense_weight(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An empty dense weight is rejected."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "empty_dense.pt"
    torch.save({"layer.weight": torch.empty(0, 4)}, checkpoint)

    assert (
        _run_checkpoint_deploy(
            checkpoint,
            tmp_path / "out",
            digest=_checkpoint_digest(checkpoint),
        )
        == 1
    )
    assert "must have non-zero 2D shape" in capsys.readouterr().out


def test_deploy_rejects_non_finite_dense_weight(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A dense weight with non-finite values is rejected."""
    torch = pytest.importorskip("torch")
    weight = torch.randn(4, 4, dtype=torch.float32)
    weight[0, 0] = torch.nan
    checkpoint = tmp_path / "nan_dense.pt"
    torch.save({"layer.weight": weight}, checkpoint)

    assert (
        _run_checkpoint_deploy(
            checkpoint,
            tmp_path / "out",
            digest=_checkpoint_digest(checkpoint),
        )
        == 1
    )
    assert "contains non-finite values" in capsys.readouterr().out


def test_deploy_rejects_excessive_dense_parameter_count(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Too many dense parameters are rejected."""
    torch = pytest.importorskip("torch")
    expanded_weight = torch.ones(1, dtype=torch.float32).expand(1, 20_000_001)
    checkpoint = tmp_path / "too_many_dense_params.pt"
    torch.save({"layer.weight": expanded_weight}, checkpoint)

    assert (
        _run_checkpoint_deploy(
            checkpoint,
            tmp_path / "out",
            digest=_checkpoint_digest(checkpoint),
        )
        == 1
    )
    assert "dense parameter count exceeds safety limit" in capsys.readouterr().out


def test_deploy_rejects_incompatible_dense_weight_chain(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Dense weights whose shapes do not chain are rejected."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "bad_chain.pt"
    torch.save(
        {
            "layer_a.weight": torch.randn(3, 4, dtype=torch.float32),
            "layer_b.weight": torch.randn(2, 5, dtype=torch.float32),
        },
        checkpoint,
    )

    assert (
        _run_checkpoint_deploy(
            checkpoint,
            tmp_path / "out",
            digest=_checkpoint_digest(checkpoint),
        )
        == 1
    )
    assert "not composition-compatible" in capsys.readouterr().out


def test_deploy_reports_checkpoint_trust_failure(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A file that changed since its digest was stated ends the command before it is read."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "model.pt"
    torch.save({"layer.weight": torch.ones(2, 2)}, checkpoint)
    digest = _checkpoint_digest(checkpoint)
    torch.save({"layer.weight": torch.zeros(2, 2)}, checkpoint)

    assert _run_checkpoint_deploy(checkpoint, tmp_path / "out", digest=digest) == 1
    assert "Error: SHA-256 mismatch for checkpoint: model.pt" in capsys.readouterr().out


@pytest.mark.parametrize("state", ["list", "number as a name"])
def test_deploy_rejects_non_string_state_dictionary(
    state: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Checkpoint payloads must be dictionaries with string keys."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "model.pt"
    tensor = torch.ones(2, 2)
    torch.save([tensor] if state == "list" else {1: tensor}, checkpoint)

    digest = _checkpoint_digest(checkpoint)
    assert _run_checkpoint_deploy(checkpoint, tmp_path / "out", digest=digest) == 1
    assert "state_dict-like dictionary" in capsys.readouterr().out


@pytest.mark.parametrize("content", ["whole model", "half a file", "no file of PyTorch", "nothing"])
def test_deploy_names_a_file_that_holds_no_plain_tensors(
    content: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The command says what to save, and never how to load the file with code execution."""
    torch = pytest.importorskip("torch")
    checkpoint = tmp_path / "model.pt"
    if content == "whole model":
        torch.save(torch.nn.Linear(2, 2), checkpoint)
    elif content == "half a file":
        torch.save({"layer.weight": torch.ones(2, 2)}, checkpoint)
        whole = checkpoint.read_bytes()
        checkpoint.write_bytes(whole[: len(whole) // 2])
    else:
        checkpoint.write_bytes(b"" if content == "nothing" else b"# weights of the model")

    digest = _checkpoint_digest(checkpoint)
    assert _run_checkpoint_deploy(checkpoint, tmp_path / "out", digest=digest) == 1
    printed = capsys.readouterr()
    assert printed.out.splitlines()[-1] == (
        "Error: model.pt cannot be loaded as plain tensors on cpu. "
        "Save the model's state_dict() with torch.save()."
    )
    assert "weights_only" not in printed.out + printed.err
