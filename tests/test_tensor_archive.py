# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tensor archive migration and checkpoint integrity

"""Read the released weights, verify migration and exercise malformed archives."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

import torch
from safetensors import SafetensorError
from safetensors.torch import save

from sc_neurocore.security.checkpoint_loading import (
    CheckpointTrustError,
    safe_load_checkpoint,
    safe_load_legacy_checkpoint,
)
from sc_neurocore.security.tensor_archive import save_tensor_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> Any:
    """Pass the digest of a test's own archive through the normal trust check."""
    return safe_load_checkpoint(
        path, trusted_sha256={path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    )


def test_migrated_archives_match_the_record() -> None:
    """Each shipped checkpoint matches its digest, layout and number of tensors."""
    records = json.loads((ROOT / "security/model_weight_migration.json").read_bytes())["models"]
    assert len({row["path"] for row in records}) == len(records) == 8
    for row in records:
        path = ROOT / row["path"]
        trust = {path.name: row["sha256"]}
        if "vertex" in path.parts:
            model = safe_load_legacy_checkpoint(path, trusted_sha256=trust)
            state = model["net"]
            best_epoch = {"dcls_max_standard_lif_seed2": 131, "dcls_max_standard_lif_seed4": 128}
            assert model["epoch"] == (149 if path.stem == "last" else best_epoch[path.parent.name])
        else:
            model = safe_load_checkpoint(path, trusted_sha256=trust)
            state = model.get("model_state_dict", model)
        assert all(isinstance(value, torch.Tensor) for value in state.values())
        assert len(state) + len(model.get("sc_weights", [])) == row["tensors"]


def test_shared_storage_and_module_versions_round_trip(tmp_path: Path) -> None:
    """A view of a parameter and its state dictionary survive a CPU round trip."""
    layer = torch.nn.Linear(4, 3)
    path = tmp_path / "layer.safetensors"
    save_tensor_checkpoint(
        {"state": layer.state_dict(), "views": [layer.weight.T], "bias": None}, path
    )
    record = _load(path)
    assert record["bias"] is None
    assert record["state"]._metadata == vars(layer.state_dict())["_metadata"]
    assert torch.equal(record["views"][0], layer.weight.T)
    copy = torch.nn.Linear(4, 3)
    copy.load_state_dict(record["state"])
    assert torch.equal(copy.weight, layer.weight)


def test_entries_that_share_memory_are_stored_apart(tmp_path: Path) -> None:
    """One tensor under two names, and a slice of it, come back as three tensors."""
    weights = torch.arange(6.0).reshape(3, 2)
    path = tmp_path / "shared.safetensors"
    save_tensor_checkpoint({"weights": weights, "again": weights, "views": [weights[:2]]}, path)
    record = _load(path)
    assert torch.equal(record["weights"], weights)
    assert torch.equal(record["again"], weights)
    assert torch.equal(record["views"][0], weights[:2])


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("described", [False, True])
def test_tensors_go_to_the_requested_device(tmp_path: Path, legacy: bool, described: bool) -> None:
    """Both readers honour ``map_location`` for a plain archive and for a described one."""
    path = tmp_path / "weights.safetensors"
    if described:
        save_tensor_checkpoint({"weight": torch.ones(2)}, path)
    else:
        path.write_bytes(save({"weight": torch.ones(2)}))
    trust = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    load = safe_load_legacy_checkpoint if legacy else safe_load_checkpoint
    assert load(path, trusted_sha256=trust, map_location="meta")["weight"].device.type == "meta"
    assert load(path, trusted_sha256=trust)["weight"].device.type == "cpu"


def test_verified_plain_state_dict_and_wrong_format(tmp_path: Path) -> None:
    """Accept plain Safetensors, refuse digest drift and never fall back to pickle."""
    path = tmp_path / "plain.safetensors"
    path.write_bytes(save({"weight": torch.ones(2)}))
    assert torch.equal(_load(path)["weight"], torch.ones(2))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    torch.save({"weight": torch.ones(2)}, path)
    with pytest.raises(CheckpointTrustError):
        safe_load_checkpoint(path, trusted_sha256={path.name: digest})
    with pytest.raises(SafetensorError):
        _load(path)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({1: torch.ones(1)}, "keys must be strings"),
        ({"layer": object()}, "unsupported checkpoint value"),
        ({"accuracy": 0.5}, "must contain tensors"),
        ({"x.y": torch.ones(1), "x": {"y": torch.ones(1)}}, "duplicate tensor path"),
        ({"__metadata__": torch.ones(1)}, "reserves the tensor name"),
        ({"x": torch.ones(1), "loss": float("nan")}, "not JSON compliant"),
        ({"x": torch.ones(1), "loss": [float("inf")]}, "not JSON compliant"),
    ],
)
def test_unrepresentable_values_are_refused(tmp_path: Path, payload: Any, message: str) -> None:
    """A lossy conversion fails before any output is written."""
    path = tmp_path / "bad.safetensors"
    with pytest.raises(ValueError, match=message):
        save_tensor_checkpoint(payload, path)
    assert not path.exists()


def test_wrong_output_extension(tmp_path: Path) -> None:
    """A Safetensors writer must not silently produce a PyTorch path."""
    with pytest.raises(ValueError, match="must end"):
        save_tensor_checkpoint({"x": torch.ones(1)}, tmp_path / "x.pt")


@pytest.mark.parametrize(
    ("descriptor", "message"),
    [
        ({"tensor": "missing"}, "missing or repeated"),
        ({"items": {}, "versions": None}, "incomplete checkpoint"),
        ({"items": {}, "versions": 2}, "invalid module versions"),
        ({"other": 1}, "invalid checkpoint mapping"),
        ({"items": {"x": {"tensor": "x"}}, "versions": None, "more": 1}, "invalid checkpoint map"),
        ({"items": [{"tensor": "x"}], "versions": None}, "invalid checkpoint mapping"),
        ({"items": {"a": {"tensor": "x"}, "b": {"tensor": "x"}}, "versions": None}, "or repeated"),
        ({"tensor": "x"}, "incomplete checkpoint descriptor"),
    ],
)
def test_inconsistent_tensor_descriptor(tmp_path: Path, descriptor: object, message: str) -> None:
    """An invalid descriptor may neither invent a tensor nor discard one."""
    path = tmp_path / "bad.safetensors"
    path.write_bytes(
        save({"x": torch.zeros(1)}, metadata={"sc_neurocore.checkpoint.v1": json.dumps(descriptor)})
    )
    with pytest.raises(ValueError, match=message):
        _load(path)


def test_migration_proof_rejects_changed_values() -> None:
    """Check signed zero, data types, module versions, metadata, and the length and order of containers."""
    from tools.verify_weight_migration import compare_weights

    layer = torch.nn.Linear(2, 1)
    left = layer.state_dict()
    right = layer.state_dict()
    assert (
        compare_weights({"net": left, "scores": [0.25]}, {"net": right, "scores": [0.25]}, "layer")
        == 2
    )
    vars(right)["_metadata"][""]["version"] += 1
    with pytest.raises(ValueError, match="module versions"):
        compare_weights(left, right, "layer")
    with pytest.raises(ValueError, match="tensor differs"):
        compare_weights(torch.tensor(-0.0), torch.tensor(0.0), "zero")
    with pytest.raises(ValueError, match="tensor differs"):
        compare_weights(torch.zeros(1), torch.zeros(1, dtype=torch.int32), "dtype")
    with pytest.raises(ValueError, match="tensor differs"):
        compare_weights(torch.ones(2, 3), torch.ones(3, 2), "shape")
    with pytest.raises(ValueError, match="training metadata"):
        compare_weights(True, 1, "rounded")
    with pytest.raises(ValueError, match="training metadata"):
        compare_weights(0.25, 0.5, "score")
    with pytest.raises(ValueError, match="list differs"):
        compare_weights([1], [], "scores")
    with pytest.raises(ValueError, match="list differs"):
        compare_weights([1], [1, 2], "scores")
    with pytest.raises(ValueError, match="mapping differs"):
        compare_weights({"a": 1, "b": 2}, {"b": 2, "a": 1}, "order")


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ('"loss":NaN', "non-finite"),
        ('"loss":Infinity', "non-finite"),
        ('"loss":-Infinity', "non-finite"),
        ('"loss":[1e400]', "non-finite"),
        ('"epoch":1,"epoch":2', "duplicate checkpoint field"),
    ],
)
@pytest.mark.parametrize("legacy", [False, True])
def test_lossy_checkpoint_metadata_is_refused(
    tmp_path: Path, fields: str, message: str, legacy: bool
) -> None:
    """Both readers reject training data the writer cannot preserve faithfully."""
    path = tmp_path / "training.safetensors"
    descriptor = '{"items":{"x":{"tensor":"x"},' + fields + '},"versions":null}'
    data = save({"x": torch.ones(1)}, metadata={"sc_neurocore.checkpoint.v1": descriptor})
    path.write_bytes(data)
    load = safe_load_legacy_checkpoint if legacy else safe_load_checkpoint
    with pytest.raises(ValueError, match=message):
        load(path, trusted_sha256={path.name: hashlib.sha256(data).hexdigest()})


def test_finite_training_metadata_round_trip(tmp_path: Path) -> None:
    """Keep large finite loss values and boolean flags alongside the actual tensor."""
    path = tmp_path / "training.safetensors"
    history = [1e300, -1e-300, 0.0]
    save_tensor_checkpoint({"x": torch.ones(1), "loss": history, "done": True}, path)
    loaded = _load(path)
    assert loaded["loss"] == history
    assert loaded["done"] is True
