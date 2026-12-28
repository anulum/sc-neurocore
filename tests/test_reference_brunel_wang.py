# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — independent Brunel-Wang primary-equation receipt

"""Recompute the Methods 2.2--2.3 pyramidal-cell specialization independently."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct

import pytest

from sc_neurocore.neurons.models.brunel_wang import BrunelWangNeuron

_RECEIPT = (
    Path(__file__).parents[1]
    / "src/sc_neurocore/neurons/reference_trace_data/brunel_wang_2001_pyramidal.json"
)


def _gates(index: int) -> tuple[float, float, float, float]:
    return (
        14.0 + 6.0 * (1.0 + math.sin(index * 0.071)),
        28.0 + 12.0 * (1.0 + math.cos(index * 0.053)),
        140.0 + 60.0 * (1.0 + math.sin(index * 0.037 + 0.2)),
        15.0 + 10.0 * (1.0 + math.cos(index * 0.089)),
    )


def _oracle() -> tuple[list[tuple[float, float, float]], list[int]]:
    v, refractory, dt = -70.0, 0.0, 0.1
    rows: list[tuple[float, float, float]] = []
    event_indices: list[int] = []
    for index in range(256):
        ext, ampa, nmda, gaba = _gates(index)
        if refractory > 0.0:
            v, refractory, event = -55.0, max(0.0, refractory - dt), 0
        else:

            def derivative(voltage: float) -> float:
                block = 1.0 / (1.0 + math.exp(-0.062 * voltage) / 3.57)
                current = -2.08 * voltage * ext - 0.104 * voltage * ampa
                current -= 0.327 * block * voltage * nmda
                current -= 1.25 * (voltage + 70.0) * gaba
                return -(voltage + 70.0) / 20.0 + current / 500.0

            k1 = derivative(v)
            midpoint = v + 0.5 * dt * k1
            candidate = v + dt * derivative(midpoint)
            if candidate >= -50.0:
                v, refractory, event = -55.0, 2.0, 1
            else:
                v, event = candidate, 0
        if event:
            event_indices.append(index)
        rows.append((v, refractory, float(event)))
    return rows, event_indices


def test_primary_equation_receipt_is_reproducible() -> None:
    """Pin the independent trace hash, events, and final state."""
    receipt = json.loads(_RECEIPT.read_text(encoding="utf-8"))
    rows, indices = _oracle()
    payload = b"".join(struct.pack("<ddd", *row) for row in rows)
    assert hashlib.sha256(payload).hexdigest() == receipt["oracle"]["trace_sha256"]
    assert indices == receipt["oracle"]["event_indices"]
    assert rows[-1][:2] == pytest.approx(
        (receipt["oracle"]["final_voltage_mv"], receipt["oracle"]["final_refractory_ms"]),
        abs=0.0,
    )


def test_the_membrane_moves_as_its_units_say() -> None:
    """Compute the membrane in siemens, volts, farads and seconds beside the model."""
    neuron = BrunelWangNeuron(v_threshold=100.0)
    volts, seconds = -0.070, 1.0e-4
    for index in range(256):
        ext, ampa, nmda, gaba = _gates(index)

        def derivative(v: float) -> float:
            block = 1.0 / (1.0 + math.exp(-62.0 * v) / 3.57)
            siemens = 2.08e-9 * ext + 0.104e-9 * ampa + 0.327e-9 * block * nmda
            amperes = -siemens * v - 1.25e-9 * (v + 0.070) * gaba - 25.0e-9 * (v + 0.070)
            return amperes / 0.5e-9

        volts += seconds * derivative(volts + 0.5 * seconds * derivative(volts))
        neuron.step(ext, ampa, nmda, gaba)
        assert neuron.v == pytest.approx(1.0e3 * volts, abs=1.0e-9)
    assert neuron.v > -50.0


def test_the_background_of_the_paper_holds_a_cell_at_its_threshold() -> None:
    """800 synapses at 3 Hz with a decay of 2 ms are a gate of 4.8, just too weak alone."""
    neuron = BrunelWangNeuron()
    assert sum(neuron.step(800 * 0.003 * 2.0) for _ in range(20_000)) == 0
    assert neuron.v == pytest.approx(neuron.v_threshold, abs=0.05)
    assert sum(neuron.step(1.1 * 4.8) for _ in range(20_000)) > 0


def test_hand_model_matches_independent_primary_equation() -> None:
    """Keep the maintained class bound to every independent observable."""
    expected, _ = _oracle()
    neuron = BrunelWangNeuron()
    actual = []
    for index in range(256):
        event = neuron.step(*_gates(index))
        actual.append((neuron.v, neuron.get_state()["ref_remaining"], float(event)))
    assert actual == expected
