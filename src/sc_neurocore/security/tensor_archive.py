# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Portable tensor checkpoints with data-only metadata

"""Store model state, scalar training results and ordered SC exports in Safetensors."""

from __future__ import annotations

from collections import OrderedDict
import json
import math
from pathlib import Path
from typing import Any

import torch

_SCHEMA = "sc_neurocore.checkpoint.v1"


class _VersionedState(OrderedDict[str, Any]):
    """Keep the module version map PyTorch consults during state loading."""

    _metadata: dict[str, Any]


def _refuse_taken_name(name: str, tensors: dict[str, torch.Tensor]) -> None:
    """Refuse a tensor name that is in use already or that the format keeps for itself."""
    if name in tensors:
        raise ValueError(f"duplicate tensor path {name}")
    if name == "__metadata__":
        raise ValueError("the format reserves the tensor name __metadata__")


def save_tensor_checkpoint(payload: dict[str, Any], path: str | Path) -> None:
    """Write a Safetensors checkpoint without serialising executable Python objects.

    The original layer names, order and PyTorch module versions are recorded
    alongside the weights. Exported matrices can share storage with a layer,
    so each entry is copied to an independent contiguous CPU tensor. A tensor
    called ``__metadata__`` is refused: the format keeps that name for itself.
    """
    from safetensors.torch import save_file

    if Path(path).suffix != ".safetensors":
        raise ValueError("checkpoint output must end in .safetensors")
    tensors: dict[str, torch.Tensor] = {}

    def encode(value: object, name: str) -> object:
        """Replace tensors with references while retaining container order."""
        if isinstance(value, torch.Tensor):
            _refuse_taken_name(name, tensors)
            tensors[name] = value.detach().cpu().contiguous().clone()
            return {"tensor": name}
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise ValueError("checkpoint keys must be strings")
            items = {
                key: encode(item, f"{name}.{key}" if name else key) for key, item in value.items()
            }
            return {"items": items, "versions": getattr(value, "_metadata", None)}
        if isinstance(value, list):
            return [encode(item, f"{name}.{index}") for index, item in enumerate(value)]
        if value is None or isinstance(value, (str, int, float)):
            return value
        raise ValueError(f"unsupported checkpoint value at {name}")

    descriptor = json.dumps(encode(payload, ""), allow_nan=False, separators=(",", ":"))
    if not tensors:
        raise ValueError("checkpoint must contain tensors")
    save_file(tensors, str(path), metadata={_SCHEMA: descriptor})


def _finite_float(text: str) -> float:
    """Reject non-finite literals and overflow in scalar training metadata."""
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("non-finite checkpoint number")
    return value


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Preserve field order without silently replacing earlier values."""
    fields: dict[str, Any] = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError(f"duplicate checkpoint field {key!r}")
        fields[key] = value
    return fields


def decode_tensor_checkpoint(data: bytes, device: str | torch.device) -> dict[str, Any]:
    """Read verified bytes once and account for each tensor exactly once.

    Safetensors validates the header and tensor bounds before we inspect
    the embedded JSON. Reading the same bytes avoids reopening the path
    after the digest check. Plain state dictionaries need no descriptor.
    """
    from safetensors.torch import load

    tensors = load(data)
    end = 8 + int.from_bytes(data[:8], "little")
    metadata = json.loads(data[8:end]).get("__metadata__") or {}
    if _SCHEMA not in metadata:
        return {key: tensor.to(device) for key, tensor in tensors.items()}

    def decode(value: Any) -> Any:
        """Resolve each reference against the remaining tensor map."""
        if isinstance(value, list):
            return [decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        if value.keys() == {"tensor"} and isinstance(value["tensor"], str):
            tensor = tensors.pop(value["tensor"], None)
            if tensor is None:
                raise ValueError("missing or repeated tensor reference")
            return tensor.to(device)
        if value.keys() != {"items", "versions"} or not isinstance(value["items"], dict):
            raise ValueError("invalid checkpoint mapping")
        items = {key: decode(item) for key, item in value["items"].items()}
        return _restore_versions(items, value["versions"])

    descriptor = json.loads(
        metadata[_SCHEMA],
        parse_float=_finite_float,
        parse_constant=_finite_float,
        object_pairs_hook=_unique_fields,
    )
    payload = decode(descriptor)
    if tensors or not isinstance(payload, dict):
        raise ValueError("incomplete checkpoint descriptor")
    return payload


def _restore_versions(items: dict[str, Any], versions: object) -> dict[str, Any]:
    """Attach the saved module versions only to versioned state dictionaries."""
    if versions is None:
        return items
    if not isinstance(versions, dict):
        raise ValueError("invalid module versions")
    state = _VersionedState(items)
    state._metadata = versions
    return state
