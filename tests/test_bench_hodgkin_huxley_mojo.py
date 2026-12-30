# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Test of the Hodgkin-Huxley reference receipt

"""Replay the stored receipt of the 1952 model with the public neuron."""

from __future__ import annotations

import hashlib
import json
import struct

import pytest

from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron
from tests.studio_linked_installation import REPOSITORY

_RECEIPT = REPOSITORY / "src/sc_neurocore/neurons/reference_receipts/hodgkin_huxley_1952.json"


def test_reference_receipt_replays_bounded_state_and_exact_events() -> None:
    """Bind the 1952 profile to exact events and a cross-libm state bound."""
    receipt = json.loads(_RECEIPT.read_text(encoding="utf-8"))
    neuron = HodgkinHuxleyNeuron()
    digest = hashlib.sha256()
    event_indices: list[int] = []
    for index in range(receipt["oracle"]["steps"]):
        event = neuron.step(receipt["drive"]["current"])
        if event:
            event_indices.append(index)
        digest.update(struct.pack("<4dq", neuron.v, neuron.m, neuron.h, neuron.n, event))
    assert event_indices == receipt["oracle"]["event_indices"]
    assert len(event_indices) == receipt["oracle"]["events"]
    final_state = [neuron.v, neuron.m, neuron.h, neuron.n]
    binary_trace_matches = digest.hexdigest() == receipt["oracle"]["trace_sha256"]
    assert binary_trace_matches or final_state == pytest.approx(
        receipt["oracle"]["final_state"], rel=0.0, abs=5.0e-13
    )
