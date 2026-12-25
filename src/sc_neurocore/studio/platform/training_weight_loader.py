# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio trusted training weight loader

"""Trusted, fail-closed loader for portable Training Monitor weight payloads."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO

from sc_neurocore.studio.platform.training_weights import (
    STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION,
)
from sc_neurocore.studio.training_refusals import (
    STORED_WEIGHTS_KEY,
    STORED_WEIGHTS_NO_CHECKPOINT,
    STORED_WEIGHTS_NO_MODEL,
    STORED_WEIGHTS_RESUME,
    STORED_WEIGHTS_SCHEMA,
    STORED_WEIGHTS_UNREADABLE,
    TrainingRefusal,
)


def load_training_weight_state_dict(payload: bytes) -> Mapping[str, object]:
    """Deserialize a verified torch checkpoint payload into a state dictionary.

    The loader is the trusted boundary that runs only after
    :func:`sc_neurocore.studio.platform.training_weights.materialize_training_weight_payload`
    has verified the payload digest and byte size against the restore plan. It
    restricts unpickling to tensor storages and primitive containers through
    ``weights_only=True`` and rejects any payload that does not carry the
    expected portable training checkpoint schema or a string-keyed model state
    dictionary.

    Parameters
    ----------
    payload : bytes
        Raw bytes of a ``studio.training.torch-state-dict.v1`` checkpoint that
        was produced by the Studio Training Monitor and already passed digest
        verification.

    Returns
    -------
    Mapping[str, object]
        The string-keyed model state dictionary extracted from the checkpoint.

    Raises
    ------
    TrainingRefusal
        If the payload cannot be safely deserialized, does not carry the
        expected schema, or does not contain a string-keyed model state
        dictionary.
    """
    import torch  # local import: torch is an optional research dependency.

    try:
        loaded = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
    except Exception as exc:  # torch raises many concrete deserialization types.
        raise TrainingRefusal(STORED_WEIGHTS_UNREADABLE) from exc
    if not isinstance(loaded, Mapping):
        raise TrainingRefusal(STORED_WEIGHTS_NO_CHECKPOINT)
    if loaded.get("schema_version") != STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION:
        raise TrainingRefusal(STORED_WEIGHTS_SCHEMA)
    state_dict = loaded.get("model_state_dict")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise TrainingRefusal(STORED_WEIGHTS_NO_MODEL)
    for key in state_dict:
        if not isinstance(key, str) or not key:
            raise TrainingRefusal(STORED_WEIGHTS_KEY)
    return dict(state_dict)


def load_training_resume_block(payload: bytes) -> Mapping[str, object]:
    """Deserialize the saved run position from a verified checkpoint payload.

    Same trusted boundary and same ``weights_only=True`` restriction as
    :func:`load_training_weight_state_dict`: the resume block holds optimiser
    tensors and plain generator state, never opaque pickled objects, precisely
    so this guarantee survives.

    Parameters
    ----------
    payload : bytes
        Raw bytes of a checkpoint that already passed digest verification.

    Returns
    -------
    Mapping[str, object]
        The ``resume_state`` block, or an empty mapping when the checkpoint
        was written by a build that recorded no position. An empty mapping
        supports a warm start and nothing more.

    Raises
    ------
    TrainingRefusal
        The payload cannot be safely deserialized or carries an unsupported
        schema.
    """
    import torch  # local import: torch is an optional research dependency.

    try:
        loaded = torch.load(BytesIO(payload), weights_only=True, map_location="cpu")
    except Exception as exc:  # torch raises many concrete deserialization types.
        raise TrainingRefusal(STORED_WEIGHTS_UNREADABLE) from exc
    if not isinstance(loaded, Mapping):
        raise TrainingRefusal(STORED_WEIGHTS_NO_CHECKPOINT)
    if loaded.get("schema_version") != STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION:
        raise TrainingRefusal(STORED_WEIGHTS_SCHEMA)
    resume = loaded.get("resume_state")
    if resume is None:
        return {}
    if not isinstance(resume, Mapping):
        raise TrainingRefusal(STORED_WEIGHTS_RESUME)
    return dict(resume)


__all__ = ["load_training_resume_block", "load_training_weight_state_dict"]
