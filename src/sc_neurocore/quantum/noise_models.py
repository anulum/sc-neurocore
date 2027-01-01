# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — IBM Heron r2 calibration parameters (2024)

"""Noise of single gates and of the readout, with the calibration of IBM Heron r2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class HeronR2NoiseParams:
    """IBM Heron r2 calibration parameters (2024).

    Attributes
    ----------
    cx_error : float, default=0.005
        Error of a gate on two qubits.
    single_qubit_error : float, default=0.0003
        Error of a gate on one qubit.
    t1_us : float, default=300.0
        Time in which the excited state decays to a share of 1/e.
    t2_us : float, default=200.0
        Time in which a superposition loses its phase to a share of 1/e.
    readout_0to1 : float, default=0.01
        Probability of reading a one from the state 0.
    readout_1to0 : float, default=0.02
        Probability of reading a zero from the state 1.
    gate_time_1q_ns : float, default=25.0
        Length of a gate on one qubit.
    gate_time_2q_ns : float, default=100.0
        Length of a gate on two qubits.

    Raises
    ------
    ValueError
        If a time constant is not positive, if ``t2_us`` is more than twice ``t1_us``, which
        no qubit can have, or if a gate takes less than no time.
    """

    cx_error: float = 0.005
    single_qubit_error: float = 0.0003
    t1_us: float = 300.0
    t2_us: float = 200.0
    readout_0to1: float = 0.01
    readout_1to0: float = 0.02
    gate_time_1q_ns: float = 25.0
    gate_time_2q_ns: float = 100.0

    def __post_init__(self) -> None:
        """Refuse times that no device can have."""
        if not (self.t1_us > 0.0 and 0.0 < self.t2_us <= 2.0 * self.t1_us):
            raise ValueError(
                f"t1_us has to be positive and t2_us within (0, 2 t1_us], "
                f"not {self.t1_us} and {self.t2_us}"
            )
        if not (self.gate_time_1q_ns >= 0.0 and self.gate_time_2q_ns >= 0.0):
            raise ValueError("gate times have to be 0 ns or more")


class HeronR2NoiseModel:
    """Noise channels of a device with the given calibration.

    Parameters
    ----------
    params : HeronR2NoiseParams | None, default=None
        The calibration; that of 2024 without it.
    """

    def __init__(self, params: HeronR2NoiseParams | None = None) -> None:
        self.params = params or HeronR2NoiseParams()

    def depolarizing_channel(self, p: float) -> list[np.ndarray[Any, Any]]:
        """Kraus operators for single-qubit depolarizing channel."""
        I = np.eye(2, dtype=complex)
        X = np.array([[0, 1], [1, 0]], dtype=complex)
        Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        Z = np.array([[1, 0], [0, -1]], dtype=complex)
        return [
            np.sqrt(1 - p) * I,
            np.sqrt(p / 3) * X,
            np.sqrt(p / 3) * Y,
            np.sqrt(p / 3) * Z,
        ]

    def amplitude_damping(self, gamma: float) -> list[np.ndarray[Any, Any]]:
        """Kraus operators for amplitude damping (T1 decay)."""
        K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
        K1 = np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
        return [K0, K1]

    def phase_damping(self, gamma: float) -> list[np.ndarray[Any, Any]]:
        """Kraus operators for phase damping (T2 decay)."""
        K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]], dtype=complex)
        K1 = np.array([[0, 0], [0, np.sqrt(gamma)]], dtype=complex)
        return [K0, K1]

    def thermal_relaxation(self, time_ns: float) -> list[np.ndarray[Any, Any]]:
        """Return the Kraus operators of a qubit that waits.

        Parameters
        ----------
        time_ns : float
            How long it waits.

        Returns
        -------
        list[np.ndarray[Any, Any]]
            Amplitude damping after T1, followed by the phase damping that is missing to T2:
            the excited state keeps exp(-t/T1) and a superposition exp(-t/T2).

        Raises
        ------
        ValueError
            If the time is negative.
        """
        if not time_ns >= 0.0:
            raise ValueError(f"time_ns has to be 0 or more, not {time_ns}")
        time_us = time_ns * 1e-3
        pure_dephasing = 1.0 / self.params.t2_us - 0.5 / self.params.t1_us
        decay = self.amplitude_damping(-np.expm1(-time_us / self.params.t1_us))
        dephasing = self.phase_damping(-np.expm1(-2.0 * time_us * pure_dephasing))
        return [late @ early for late in dephasing for early in decay]

    def coherence_limit(self, qubits: int) -> float:
        """Return the error that relaxation alone causes in a gate.

        Parameters
        ----------
        qubits : int
            One or two, which selects the length of the gate.

        Returns
        -------
        float
            One minus the average fidelity of waiting for the length of the gate. A calibrated
            gate error below it contradicts the calibrated times.

        Raises
        ------
        ValueError
            If ``qubits`` is neither 1 nor 2.
        """
        if qubits not in (1, 2):
            raise ValueError(f"a gate has one or two qubits, not {qubits}")
        time_us = (self.params.gate_time_1q_ns, self.params.gate_time_2q_ns)[qubits - 1] * 1e-3
        lost = -np.expm1(-time_us / self.params.t1_us) - 2.0 * np.expm1(
            -time_us / self.params.t2_us
        )
        process_infidelity = -np.expm1(qubits * np.log1p(-lost / 4.0))
        return float(process_infidelity * 2**qubits / (2**qubits + 1))

    def apply_single_qubit_noise(self, rho: np.ndarray[Any, Any]) -> Any:
        """Apply single-qubit noise channel to density matrix."""
        kraus = self.depolarizing_channel(self.params.single_qubit_error)
        return sum(K @ rho @ K.conj().T for K in kraus)

    def apply_readout_noise(self, measurement: int) -> int:
        """Apply asymmetric readout error."""
        p = self.params
        if measurement == 0:
            return 1 if np.random.random() < p.readout_0to1 else 0
        return 0 if np.random.random() < p.readout_1to0 else 1

    def gate_fidelity_1q(self) -> float:
        """Return the fidelity of a gate on one qubit."""
        return 1.0 - self.params.single_qubit_error

    def gate_fidelity_2q(self) -> float:
        """Return the fidelity of a gate on two qubits."""
        return 1.0 - self.params.cx_error
