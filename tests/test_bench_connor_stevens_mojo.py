# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test of the Connor-Stevens reference receipt

"""Replay the stored receipt of the 1977 model with the public neuron."""

from __future__ import annotations

import hashlib
import json
import struct

from sc_neurocore.neurons.models.connor_stevens import ConnorStevensNeuron
from tests.studio_linked_installation import REPOSITORY

_RECEIPT = REPOSITORY / "src/sc_neurocore/neurons/reference_receipts/connor_stevens_1977.json"


def test_reference_receipt_replays_complete_state_and_events() -> None:
    """Bind the 1977 parameterization to an exact six-state binary receipt."""
    receipt = json.loads(_RECEIPT.read_text(encoding="utf-8"))
    neuron = ConnorStevensNeuron()
    digest = hashlib.sha256()
    event_indices: list[int] = []
    for index in range(receipt["oracle"]["steps"]):
        event = neuron.step(receipt["drive"]["current"])
        if event:
            event_indices.append(index)
        digest.update(
            struct.pack("<6dq", neuron.v, neuron.m, neuron.h, neuron.n, neuron.a, neuron.b, event)
        )
    assert event_indices == receipt["oracle"]["event_indices"]
    assert len(event_indices) == receipt["oracle"]["events"]
    assert [neuron.v, neuron.m, neuron.h, neuron.n, neuron.a, neuron.b] == receipt["oracle"][
        "final_state"
    ]
    assert digest.hexdigest() == receipt["oracle"]["trace_sha256"]
