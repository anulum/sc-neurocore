# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC→Quantum circuit compiler

"""Compile products of stochastic-computing probabilities to small quantum circuits.

A bitstream whose bits are 1 with probability p corresponds to the qubit √(1-p)|0⟩ + √p|1⟩, which
is measured as 1 with probability p. The AND of two independent streams, which multiplies their
probabilities, corresponds to a rotation of the second qubit controlled by the first: the second
qubit is then measured as 1 with the probability p_a · p_b.

The circuits are simulated here as state vectors or density matrices; nothing is sent to a device.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def sc_prob_to_statevector(p: float) -> np.ndarray[Any, Any]:
    """Encode a probability as the state of one qubit.

    Parameters
    ----------
    p : float
        Probability of a 1; values outside [0, 1] are clipped.

    Returns
    -------
    np.ndarray[Any, Any]
        The two amplitudes √(1-p) and √p.
    """
    p = float(np.clip(p, 0.0, 1.0))
    return np.array([np.sqrt(1.0 - p), np.sqrt(p)], dtype=complex)


def statevector_to_prob(sv: np.ndarray[Any, Any]) -> float:
    """Probability of measuring 1 in the state of one qubit.

    Parameters
    ----------
    sv : np.ndarray[Any, Any]
        The two amplitudes.

    Returns
    -------
    float
        Squared magnitude of the second amplitude.
    """
    return float(np.abs(sv[1]) ** 2)


# Standard quantum gates
_I = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)  # Pauli-X (NOT)
_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)  # Hadamard


def ry_gate(theta: float) -> np.ndarray[Any, Any]:
    """Matrix of a rotation about the y axis.

    Parameters
    ----------
    theta : float
        Angle in radians.

    Returns
    -------
    np.ndarray[Any, Any]
        The 2 × 2 matrix.
    """
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def prob_to_ry_angle(p: float) -> float:
    """Angle whose rotation turns |0⟩ into a qubit that is 1 with a given probability.

    Parameters
    ----------
    p : float
        Probability of a 1; values outside [0, 1] are clipped.

    Returns
    -------
    float
        The angle θ with sin²(θ/2) = p.
    """
    return float(2.0 * np.arcsin(np.sqrt(np.clip(p, 0.0, 1.0))))


@dataclass
class QuantumGate:
    """A gate and the qubits it acts on.

    Attributes
    ----------
    name : str
        Name shown in the summary.
    matrix : np.ndarray[Any, Any]
        Unitary matrix, 2 × 2 or 4 × 4.
    qubits : list[int]
        One or two qubits; the first is the more significant bit of the matrix index.
    """

    name: str
    matrix: np.ndarray[Any, Any]
    qubits: list[int]


@dataclass
class SCQuantumCircuit:
    """Gates applied one after another to qubits that start as 0.

    Attributes
    ----------
    n_qubits : int
        Number of qubits.
    gates : list[QuantumGate]
        The gates in the order of their application.
    input_qubits : list[int]
        Qubits that hold the operands.
    output_qubit : int
        Qubit whose probability of a 1 is the result.
    """

    n_qubits: int
    gates: list[QuantumGate]
    input_qubits: list[int]
    output_qubit: int

    def simulate(self) -> np.ndarray[Any, Any]:
        """Apply every gate to the state vector.

        Returns
        -------
        np.ndarray[Any, Any]
            The 2^n amplitudes; bit k of the index is qubit k.
        """
        dim = 2**self.n_qubits
        state = np.zeros(dim, dtype=complex)
        state[0] = 1.0  # |000...0⟩

        for gate in self.gates:
            state = _apply_gate(state, gate.matrix, gate.qubits, self.n_qubits)

        return state

    def output_probability(self) -> float:
        """Probability of measuring 1 on the output qubit.

        Returns
        -------
        float
            Sum of the squared magnitudes of the amplitudes in which that qubit is 1.
        """
        state = self.simulate()
        prob = 0.0
        for i in range(len(state)):
            if (i >> self.output_qubit) & 1:
                prob += np.abs(state[i]) ** 2
        return float(prob)

    def simulate_noisy(self, noise_model: Any) -> np.ndarray[Any, Any]:
        """Apply every gate, then one depolarising channel to each qubit.

        Parameters
        ----------
        noise_model : Any
            A ``HeronR2NoiseModel`` or an object with its ``depolarizing_channel`` and
            ``params.single_qubit_error``.

        Returns
        -------
        np.ndarray[Any, Any]
            Density matrix with 2^n rows and columns.
        """
        dim = 2**self.n_qubits
        state = np.zeros(dim, dtype=complex)
        state[0] = 1.0
        # Apply gates as unitary
        for gate in self.gates:
            state = _apply_gate(state, gate.matrix, gate.qubits, self.n_qubits)
        # Convert to density matrix
        rho = np.outer(state, state.conj())
        # Apply per-qubit noise
        for q in range(self.n_qubits):
            rho = _apply_single_qubit_channel(rho, noise_model, q, self.n_qubits)
        return rho

    def output_probability_noisy(self, noise_model: Any, n_shots: int = 1000) -> float:
        """Share of ones on the output qubit in sampled measurements with noise.

        Parameters
        ----------
        noise_model : Any
            As for ``simulate_noisy``, with ``apply_readout_noise`` for the measured bit.
        n_shots : int, default=1000
            Number of measurements.

        Returns
        -------
        float
            Ones divided by measurements.
        """
        rho = self.simulate_noisy(noise_model)
        # Extract output qubit probability from density matrix diagonal
        prob_1 = 0.0
        dim = 2**self.n_qubits
        for i in range(dim):
            if (i >> self.output_qubit) & 1:
                prob_1 += float(np.real(rho[i, i]))
        # Apply readout noise via sampling
        ones = sum(
            1
            for _ in range(n_shots)
            if noise_model.apply_readout_noise(1 if np.random.random() < prob_1 else 0) == 1
        )
        return ones / n_shots

    def summary(self) -> str:
        """List the gates and the output qubit.

        Returns
        -------
        str
            One line per gate between a heading and the output.
        """
        lines = [f"SCQuantumCircuit: {self.n_qubits} qubits, {len(self.gates)} gates"]
        for g in self.gates:
            lines.append(f"  {g.name} on qubit(s) {g.qubits}")
        lines.append(f"  output: qubit {self.output_qubit}")
        return "\n".join(lines)


def _apply_gate(
    state: np.ndarray[Any, Any], gate: np.ndarray[Any, Any], qubits: list[int], n_qubits: int
) -> np.ndarray[Any, Any]:
    """Apply a gate to specific qubits in a full statevector."""
    if len(qubits) == 1:
        return _apply_single_qubit_gate(state, gate, qubits[0], n_qubits)
    elif len(qubits) == 2:
        return _apply_two_qubit_gate(state, gate, qubits[0], qubits[1], n_qubits)
    raise ValueError(f"Gates on {len(qubits)} qubits not supported")


def _apply_single_qubit_gate(
    state: np.ndarray[Any, Any], gate: np.ndarray[Any, Any], qubit: int, n_qubits: int
) -> np.ndarray[Any, Any]:
    """Apply a 2x2 gate to one qubit in a multi-qubit state."""
    dim = 2**n_qubits
    new_state = np.zeros(dim, dtype=complex)
    for i in range(dim):
        bit = (i >> qubit) & 1
        i_flipped = i ^ (1 << qubit)
        if bit == 0:
            new_state[i] += gate[0, 0] * state[i] + gate[0, 1] * state[i_flipped]
        else:
            new_state[i] += gate[1, 0] * state[i_flipped] + gate[1, 1] * state[i]
    return new_state


def _apply_two_qubit_gate(
    state: np.ndarray[Any, Any], gate: np.ndarray[Any, Any], q0: int, q1: int, n_qubits: int
) -> np.ndarray[Any, Any]:
    """Apply a 4x4 gate to two qubits."""
    dim = 2**n_qubits
    new_state = np.zeros(dim, dtype=complex)
    for i in range(dim):
        b0 = (i >> q0) & 1
        b1 = (i >> q1) & 1
        row = b0 * 2 + b1
        for col in range(4):
            cb0 = (col >> 1) & 1
            cb1 = col & 1
            j = (i & ~(1 << q0) & ~(1 << q1)) | (cb0 << q0) | (cb1 << q1)
            new_state[i] += gate[row, col] * state[j]
    return new_state


def _apply_single_qubit_channel(
    rho: np.ndarray[Any, Any], noise_model: Any, qubit: int, n_qubits: int
) -> np.ndarray[Any, Any]:
    """Apply single-qubit noise channel to one qubit of a multi-qubit density matrix."""
    dim = 2**n_qubits
    # Get Kraus operators for the noise channel
    kraus_ops = noise_model.depolarizing_channel(noise_model.params.single_qubit_error)
    new_rho = np.zeros_like(rho)
    for K_small in kraus_ops:
        # Embed 2x2 Kraus op into full space acting on `qubit`
        K_full = np.zeros((dim, dim), dtype=complex)
        for i in range(dim):
            for j in range(dim):
                bi = (i >> qubit) & 1
                bj = (j >> qubit) & 1
                # Other bits must match
                i_other = i & ~(1 << qubit)
                j_other = j & ~(1 << qubit)
                if i_other == j_other:
                    K_full[i, j] = K_small[bi, bj]
        new_rho += K_full @ rho @ K_full.conj().T
    return new_rho


def compile_sc_multiply(p_a: float, p_b: float) -> SCQuantumCircuit:
    """Compile the product of two probabilities, the AND of two independent bitstreams.

    The first qubit is 1 with probability ``p_a``. It controls the rotation that makes the second
    qubit 1 with probability ``p_b``, so the second one, the output, is 1 with their product.

    Parameters
    ----------
    p_a : float
        First probability; values outside [0, 1] are clipped.
    p_b : float
        Second probability, clipped in the same way.

    Returns
    -------
    SCQuantumCircuit
        Two qubits and two gates.
    """
    controlled = np.eye(4, dtype=complex)
    controlled[2:, 2:] = ry_gate(prob_to_ry_angle(p_b))
    return SCQuantumCircuit(
        n_qubits=2,
        gates=[
            QuantumGate("Ry(p_a)", ry_gate(prob_to_ry_angle(p_a)), [0]),
            QuantumGate("controlled Ry(p_b)", controlled, [0, 1]),
        ],
        input_qubits=[0, 1],
        output_qubit=1,
    )


def compile_sc_layer(
    weights: np.ndarray[Any, Any], input_probs: np.ndarray[Any, Any]
) -> list[dict[str, Any]]:
    """Compile each product of a dense layer and simulate it.

    Every weight and its input become one multiplication circuit. The mean over the inputs is taken
    outside the circuits.

    Parameters
    ----------
    weights : np.ndarray[Any, Any]
        One row per neuron and one column per input; values outside [0, 1] are clipped.
    input_probs : np.ndarray[Any, Any]
        One probability per input, clipped in the same way.

    Returns
    -------
    list[dict[str, Any]]
        For each neuron ``neuron_idx``, ``ry_angles`` (the angles of input and weight),
        ``expected_output`` (the mean of the products) and ``quantum_output`` (the mean of the
        simulated output probabilities).
    """
    results = []
    probabilities = np.clip(input_probs, 0.0, 1.0)
    for index, row in enumerate(np.clip(weights, 0.0, 1.0)):
        pairs = [(float(x), float(w)) for x, w in zip(probabilities, row, strict=True)]
        count = max(len(pairs), 1)
        simulated = sum(compile_sc_multiply(x, w).output_probability() for x, w in pairs)
        results.append(
            {
                "neuron_idx": index,
                "ry_angles": [(prob_to_ry_angle(x), prob_to_ry_angle(w)) for x, w in pairs],
                "expected_output": sum(x * w for x, w in pairs) / count,
                "quantum_output": simulated / count,
            }
        )
    return results
