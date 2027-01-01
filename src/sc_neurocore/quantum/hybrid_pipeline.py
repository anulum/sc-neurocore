# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Trainable circuit of Ry rotations and CNOT chains, with and without noise

"""Simulate and train a circuit of layers of Ry rotations and a chain of CNOT gates.

Without a noise model the state is a vector. With one it is a density matrix: every gate is
followed by depolarising channels and the readout exchanges bits with the probabilities of the
model. The damping times of the model do not enter.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import numpy as np

from .noise_models import HeronR2NoiseModel
from .param_shift import parameter_shift_gradient


def _ry(theta: float) -> np.ndarray[Any, Any]:
    """Return the matrix of a rotation by theta about the y axis."""
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _kron_gate(gate: np.ndarray[Any, Any], qubit: int, n_qubits: int) -> np.ndarray[Any, Any]:
    """Embed a matrix of one qubit into the space of all qubits; qubit 0 is the highest bit."""
    left, right = np.eye(2**qubit), np.eye(2 ** (n_qubits - 1 - qubit))
    embedded: np.ndarray[Any, Any] = np.kron(np.kron(left, gate), right)
    return embedded


def _cnot(control: int, n_qubits: int) -> np.ndarray[Any, Any]:
    """Return the CNOT gate from a qubit to the next one in the space of all qubits."""
    index = np.arange(2**n_qubits)
    controlled = (index >> (n_qubits - 1 - control)) & 1
    matrix = np.zeros((index.size, index.size), dtype=complex)
    matrix[index ^ (controlled << (n_qubits - 2 - control)), index] = 1.0
    return matrix


class HybridQuantumClassicalPipeline:
    """A parameterised circuit and a gradient descent on its expectation value.

    Each layer rotates every qubit by a parameter of its own and then applies CNOT gates from
    each qubit to the next. The value of the circuit is the mean of the product of Z on all qubits.

    Parameters
    ----------
    n_qubits : int, default=2
        Number of qubits.
    n_layers : int, default=1
        Number of layers.
    noise_model : HeronR2NoiseModel | None, default=None
        Errors of the gates and of the readout. ``params.single_qubit_error`` is the probability
        of an error after a rotation, ``params.cx_error`` the probability that a CNOT disturbs
        at least one of its two qubits. The qubits that wait for a CNOT relax for
        ``params.gate_time_2q_ns`` with T1 and T2. ``None`` simulates the circuit without
        errors.

    Raises
    ------
    TypeError
        If ``noise_model`` is neither ``None`` nor a ``HeronR2NoiseModel``.
    """

    def __init__(
        self, n_qubits: int = 2, n_layers: int = 1, noise_model: HeronR2NoiseModel | None = None
    ) -> None:
        if noise_model is not None and not isinstance(noise_model, HeronR2NoiseModel):
            raise TypeError(
                f"noise_model must be a HeronR2NoiseModel or None, not {type(noise_model).__name__}"
            )
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.noise_model = noise_model
        self.n_params = n_qubits * n_layers

    def circuit(self, params: np.ndarray[Any, Any]) -> float:
        """Return the mean of the product of Z on all qubits.

        Parameters
        ----------
        params : np.ndarray[Any, Any]
            One angle in radians for each qubit of each layer.

        Returns
        -------
        float
            A value in [-1, 1].
        """
        if self.noise_model is not None:
            return self._noisy_circuit(params, self.noise_model)
        state = np.zeros(2**self.n_qubits, dtype=complex)
        state[0] = 1.0
        for gate, _ in self._gates(params):
            state = gate @ state
        ones = np.array([index.bit_count() for index in range(state.size)])
        return float(np.sum((-1.0) ** ones * np.abs(state) ** 2))

    def _gates(
        self, params: np.ndarray[Any, Any]
    ) -> Iterator[tuple[np.ndarray[Any, Any], tuple[int, ...]]]:
        """Yield every gate in the space of all qubits with the qubits on which it acts."""
        for angles in np.reshape(params, (self.n_layers, self.n_qubits)):
            for qubit, angle in enumerate(angles):
                yield _kron_gate(_ry(angle), qubit, self.n_qubits), (qubit,)
            for control in range(self.n_qubits - 1):
                yield _cnot(control, self.n_qubits), (control, control + 1)

    def _noisy_circuit(self, params: np.ndarray[Any, Any], noise: HeronR2NoiseModel) -> float:
        """Follow the density matrix through gates and channels and read it with errors."""
        errors = noise.params
        # Two independent errors of this size leave both qubits alone with 1 - cx_error.
        per_qubit = {1: errors.single_qubit_error, 2: 1.0 - np.sqrt(1.0 - errors.cx_error)}
        waiting = noise.thermal_relaxation(errors.gate_time_2q_ns)
        rho = np.zeros((2**self.n_qubits, 2**self.n_qubits), dtype=complex)
        rho[0, 0] = 1.0
        for gate, qubits in self._gates(params):
            rho = gate @ rho @ gate.conj().T
            disturbed = noise.depolarizing_channel(per_qubit[len(qubits)])
            # All qubits rotate at the same time; the CNOT gates follow one another.
            others = range(self.n_qubits) if len(qubits) == 2 else qubits
            for qubit in others:
                kraus = disturbed if qubit in qubits else waiting
                full = [_kron_gate(operator, qubit, self.n_qubits) for operator in kraus]
                rho = sum((k @ rho @ k.conj().T for k in full), np.zeros_like(rho))
        read_z = np.array([1.0 - 2.0 * errors.readout_0to1, 2.0 * errors.readout_1to0 - 1.0])
        readout = np.ones(1)
        for _ in range(self.n_qubits):
            readout = np.kron(readout, read_z)
        return float(np.sum(readout * np.real(np.diagonal(rho))))

    def train(
        self, n_steps: int = 100, lr: float = 0.01
    ) -> tuple[list[float], np.ndarray[Any, Any]]:
        """Minimise the value of the circuit by gradient descent from small random angles.

        Parameters
        ----------
        n_steps : int, default=100
            Number of steps.
        lr : float, default=0.01
            Factor on the gradient in every step.

        Returns
        -------
        tuple[list[float], np.ndarray[Any, Any]]
            The value before every step, and the angles after the last one.
        """
        params = np.random.randn(self.n_params) * 0.1
        history = []
        for _ in range(n_steps):
            history.append(self.circuit(params))
            params -= lr * parameter_shift_gradient(self.circuit, params)
        return history, params

    def evaluate(self, params: np.ndarray[Any, Any]) -> float:
        """Return the value of the circuit, as ``circuit`` does.

        Parameters
        ----------
        params : np.ndarray[Any, Any]
            One angle in radians for each qubit of each layer.

        Returns
        -------
        float
            A value in [-1, 1].
        """
        return self.circuit(params)
