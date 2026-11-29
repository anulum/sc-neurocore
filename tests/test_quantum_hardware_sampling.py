# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — test_quantum_hardware_sampling.py

"""Actual local quantum simulators preserve probabilities and shot order."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pytest
import qiskit
from qiskit_aer import AerSimulator
import pennylane as qml

from sc_neurocore.quantum import hardware_bridge as bridge


@pytest.mark.parametrize("backend", ["aer_simulator", "pennylane.default.qubit"])
def test_born_probabilities_and_endpoint_bits(backend: str) -> None:
    """The output-one probability equals the input mean on both real backends."""
    probabilities = np.array([0.0, 0.25, 0.75, 1.0])
    layer = bridge.QuantumHardwareLayer(4, length=8192, backend_type=backend)
    if backend == "aer_simulator":
        assert isinstance(layer._qiskit_simulator, AerSimulator)
        layer._qiskit_simulator.set_options(seed_simulator=23, max_parallel_threads=2)
    else:
        layer._pennylane_dev = qml.device("default.qubit", wires=4, seed=23)
    output = layer.forward(np.repeat(probabilities[:, None], 8192, axis=1))
    assert output.dtype == np.uint8
    assert output.shape == (4, 8192)
    assert not output[0].any()
    assert output[3].all()
    np.testing.assert_allclose(output.mean(axis=1), probabilities, atol=0.02, rtol=0)


def test_qiskit_exact_per_shot_memory_and_serial_mixing() -> None:
    """Every output column follows real Aer memory rather than histogram blocks."""
    length = 4096
    layer = bridge.QuantumHardwareLayer(2, length=length)
    layer._qiskit_simulator.set_options(seed_simulator=17, max_parallel_threads=2)
    output = layer.forward(np.full((2, length), 0.5))
    circuit = qiskit.QuantumCircuit(2, 2)
    circuit.ry(np.pi / 2, 0)
    circuit.ry(np.pi / 2, 1)
    circuit.measure(range(2), range(2))
    compiled = qiskit.transpile(circuit, layer._qiskit_simulator)
    memory = (
        layer._qiskit_simulator.run(compiled, shots=length, memory=True)
        .result()
        .get_memory(compiled)
    )
    expected = np.array(
        [[1 - int(shot[-1 - i]) for shot in memory] for i in range(2)], dtype=np.uint8
    )
    np.testing.assert_array_equal(output, expected)
    for row in output:
        assert int(np.count_nonzero(np.diff(row.astype(int)))) > length * 0.2


@pytest.mark.parametrize("backend", ["aer_simulator", "pennylane.default.qubit"])
@pytest.mark.parametrize("qubits,shots", [(1, 1), (1, 3), (2, 1)])
def test_small_sampling_shapes(backend: str, qubits: int, shots: int) -> None:
    """One-shot and one-qubit results retain the two-dimensional public shape."""
    layer = bridge.QuantumHardwareLayer(qubits, length=shots, backend_type=backend)
    output = layer.forward(np.ones((qubits, shots)))
    assert output.shape == (qubits, shots)
    assert output.all()


@pytest.mark.parametrize(
    "values",
    [
        np.array([[np.nan, 0.0]]),
        np.array([[np.inf, 0.0]]),
        np.array([[-0.1, 0.1]]),
        np.array([[0.5, 1.1]]),
        np.array([[1j, 0]]),
        np.array([["a", "b"]]),
        np.zeros((2, 2)),
        np.zeros((1, 1)),
        np.zeros(2),
    ],
)
def test_invalid_probability_arrays_are_refused(values: np.ndarray[Any, Any]) -> None:
    """Invalid domains and layouts cannot become quantum rotation angles."""
    layer = bridge.QuantumHardwareLayer(1, length=2)
    with pytest.raises(ValueError):
        layer.forward(values)


@pytest.mark.parametrize(
    "options",
    [
        {"n_qubits": 0},
        {"n_qubits": True},
        {"n_qubits": 1.5},
        {"length": 0},
        {"length": True},
        {"length": -1},
        {"backend_type": "unknown"},
    ],
)
def test_invalid_layer_configuration_is_refused(options: dict[str, Any]) -> None:
    """Invalid discrete controls fail before allocating a simulator."""
    arguments: dict[str, Any] = {"n_qubits": 1, "length": 2}
    arguments.update(options)
    with pytest.raises(ValueError):
        bridge.QuantumHardwareLayer(**arguments)


@pytest.mark.parametrize("backend", ["qiskit", "pennylane"])
def test_compatibility_backend_aliases_sample(backend: str) -> None:
    """Existing SCPN backend aliases construct and sample the intended local SDK."""
    layer = bridge.QuantumHardwareLayer(1, length=2, backend_type=backend)
    assert layer.forward(np.ones((1, 2))).all()


@pytest.mark.parametrize(
    "backend,message",
    [("aer_simulator", "Qiskit"), ("pennylane.default.qubit", "PennyLane")],
)
def test_missing_sdk_import_refuses_public_constructor(
    backend: str, message: str, tmp_path: Path
) -> None:
    """A real isolated runtime with NumPy alone refuses the absent quantum SDK."""
    dependency_root = tmp_path / "dependencies"
    dependency_root.mkdir()
    site_root = Path(np.__file__).resolve().parent.parent
    for name in ("numpy", "numpy.libs"):
        source = site_root / name
        if source.exists():
            shutil.copytree(source, dependency_root / name)
    script = """
import importlib.util
import runpy
import sys
sys.path[:0] = sys.argv[1:3]
assert importlib.util.find_spec("qiskit") is None
assert importlib.util.find_spec("qiskit_aer") is None
assert importlib.util.find_spec("pennylane") is None
namespace = runpy.run_path(sys.argv[3])
from sc_neurocore.exceptions import SCDependencyError
try:
    namespace["QuantumHardwareLayer"](1, backend_type=sys.argv[4])
except SCDependencyError as error:
    assert sys.argv[5] in str(error)
else:
    raise AssertionError("missing SDK accepted")
"""
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-S",
            "-c",
            script,
            str(dependency_root),
            str(Path(bridge.__file__).resolve().parents[2]),
            str(Path(bridge.__file__).resolve()),
            backend,
            message,
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
