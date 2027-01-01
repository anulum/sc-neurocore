# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Hardware Bridge for Quantum-Classical Hybrid execution

"""Sample probability-faithful quantum bitstreams through local quantum SDKs."""

from dataclasses import dataclass
from numbers import Integral
from typing import Any

import numpy as np

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator

    HAS_QISKIT = True
except ImportError:
    HAS_QISKIT = False

try:
    import pennylane as qml

    HAS_PENNYLANE = True
except (ImportError, AttributeError):
    HAS_PENNYLANE = False


@dataclass
class QuantumHardwareLayer:
    """Sample each input mean with output-one probability equal to that mean.

    Parameters
    ----------
    n_qubits : int
        Positive number of input streams and measured qubits.
    length : int, default 1024
        Positive input width and number of measurement shots.
    backend_type : str, default "aer_simulator"
        Either "aer_simulator" or "pennylane.default.qubit"; "qiskit" and
        "pennylane" are accepted compatibility aliases.
    """

    n_qubits: int
    length: int = 1024
    backend_type: str = "aer_simulator"
    _qiskit_simulator: Any = None
    _pennylane_dev: Any = None

    def __post_init__(self) -> None:
        """Validate discrete controls before constructing the selected simulator."""
        if (
            isinstance(self.n_qubits, bool)
            or not isinstance(self.n_qubits, Integral)
            or self.n_qubits <= 0
        ):
            raise ValueError("n_qubits must be a positive integer")
        if (
            isinstance(self.length, bool)
            or not isinstance(self.length, Integral)
            or self.length <= 0
        ):
            raise ValueError("length must be a positive integer")
        self.n_qubits = int(self.n_qubits)
        self.length = int(self.length)
        if self.backend_type not in (
            "aer_simulator",
            "qiskit",
            "pennylane.default.qubit",
            "pennylane",
        ):
            raise ValueError(f"Unknown backend: {self.backend_type}")
        if self.backend_type in ("aer_simulator", "qiskit"):
            if not HAS_QISKIT:
                from sc_neurocore.exceptions import SCDependencyError

                raise SCDependencyError("Qiskit is required for aer_simulator backend.")
            self._qiskit_simulator = AerSimulator()
        else:
            if not HAS_PENNYLANE:
                from sc_neurocore.exceptions import SCDependencyError

                raise SCDependencyError("PennyLane is required for pennylane backend.")
            self._pennylane_dev = qml.device("default.qubit", wires=self.n_qubits)

    def forward(self, input_bitstreams: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Measure streams using the exact Born-rule probability encoding.

        Parameters
        ----------
        input_bitstreams : np.ndarray[Any, Any]
            Real finite array of shape (n_qubits, length), with values in [0, 1].
            Each row's mean sets its output-one probability.

        Returns
        -------
        np.ndarray[Any, Any]
            Unsigned binary samples of shape (n_qubits, length), in shot order.

        Raises
        ------
        ValueError
            If the input shape, probability domain or backend is invalid.
        """
        values = np.asarray(input_bitstreams)
        if values.shape != (self.n_qubits, self.length) or values.dtype.kind not in "biuf":
            raise ValueError("input_bitstreams must be a real array of shape (n_qubits, length)")
        if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
            raise ValueError("input_bitstreams must contain finite probabilities in [0, 1]")
        probabilities = np.mean(values, axis=1, dtype=np.float64)
        theta = 2 * np.arccos(np.sqrt(np.clip(probabilities, 0, 1)))
        if self.backend_type in ("aer_simulator", "qiskit"):
            return self._run_qiskit(theta)
        if self.backend_type.startswith("pennylane"):
            return self._run_pennylane(theta)
        raise ValueError(f"Unknown backend: {self.backend_type}")

    def _run_qiskit(self, theta: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return individual Aer shots, retaining little-endian qubit order."""
        circuit = QuantumCircuit(self.n_qubits, self.n_qubits)
        for index in range(self.n_qubits):
            circuit.ry(theta[index], index)
        circuit.measure(range(self.n_qubits), range(self.n_qubits))
        compiled = transpile(circuit, self._qiskit_simulator)
        result = self._qiskit_simulator.run(compiled, shots=self.length, memory=True).result()
        memory = result.get_memory(compiled)
        return np.array(
            [
                [1 - int(shot[self.n_qubits - 1 - index]) for shot in memory]
                for index in range(self.n_qubits)
            ],
            dtype=np.uint8,
        )

    def _run_pennylane(self, theta: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return PennyLane shots with explicit single-shot shape normalisation."""

        def circuit(angles: np.ndarray[Any, Any]) -> Any:
            for index in range(self.n_qubits):
                qml.RY(angles[index], wires=index)
            return qml.sample(wires=range(self.n_qubits))

        samples = qml.QNode(circuit, self._pennylane_dev, shots=self.length)(theta)
        return (1 - np.asarray(samples).reshape(self.length, self.n_qubits)).T.astype(np.uint8)
