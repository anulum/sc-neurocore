# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for Quantum Bridge

"""Probability endpoints and backend selection on real quantum SDKs."""

import pytest
import numpy as np

from sc_neurocore.quantum.hardware_bridge import (
    QuantumHardwareLayer,
    HAS_QISKIT,
    HAS_PENNYLANE,
)


@pytest.mark.skipif(not HAS_QISKIT, reason="Qiskit is not installed")
def test_qiskit_backend() -> None:
    """Aer output means preserve the input probability endpoints."""
    layer = QuantumHardwareLayer(n_qubits=2, length=100, backend_type="aer_simulator")

    input_bits = np.zeros((2, 100), dtype=np.uint8)
    input_bits[0, :] = 0  # prob 0.0
    input_bits[1, :] = 1  # prob 1.0

    out_bits = layer.forward(input_bits)

    assert out_bits.shape == (2, 100)
    assert np.mean(out_bits[0, :]) < 0.1
    assert np.mean(out_bits[1, :]) > 0.9


@pytest.mark.skipif(not HAS_PENNYLANE, reason="PennyLane is not installed")
def test_pennylane_backend() -> None:
    """PennyLane output means preserve the input probability endpoints."""
    layer = QuantumHardwareLayer(n_qubits=2, length=100, backend_type="pennylane.default.qubit")

    input_bits = np.zeros((2, 100), dtype=np.uint8)
    input_bits[0, :] = 0
    input_bits[1, :] = 1

    out_bits = layer.forward(input_bits)

    assert out_bits.shape == (2, 100)
    assert np.mean(out_bits[0, :]) < 0.1
    assert np.mean(out_bits[1, :]) > 0.9


def test_quantum_hardware_bridge_rejects_unknown_backend() -> None:
    """A changed backend is refused instead of silently routed elsewhere."""
    layer = QuantumHardwareLayer.__new__(QuantumHardwareLayer)
    layer.n_qubits = 2
    layer.length = 64
    layer.backend_type = "unknown"
    layer._qiskit_simulator = None
    layer._pennylane_dev = None

    with pytest.raises(ValueError, match="Unknown backend"):
        layer.forward(np.zeros((2, 64), dtype=np.uint8))
