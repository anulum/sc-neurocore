# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fisher-Posner quantum bridge adapter

"""Quantum bridge adapter for the Fisher-Posner cognition layer.

Provides the interface between the spin pool emulator and external
quantum backends (PennyLane, Qiskit) as well as the cross-repo
orchestrator infrastructure.

This module composes with existing infrastructure rather than
duplicating it:

- Dispatches circuits to IBM Quantum through ``qiskit-ibm-runtime`` and to
  the local Aer simulator through ``qiskit-aer``.
- Produces/consumes payloads compatible with
  ``scpn_neurocore.bridge.QPUBridgeArtifact`` schema v1.
- Accepts orchestrator state dicts matching the format from
  ``scpn_phase_orchestrator.adapters.quantum_control_bridge``.

The bridge supports graceful degradation: without PennyLane installed,
``backend="auto"`` computes the synchronisation circuits by itself and
offers no phase optimisation.
"""

from __future__ import annotations

import contextlib
import importlib
import logging
import math
import operator
import os
import re
import sys
from collections.abc import Callable, Iterable
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np

logger = logging.getLogger(__name__)

try:
    import pennylane as _qml

    qml: Any = _qml
    HAS_PENNYLANE = True
except (ImportError, AttributeError):
    qml = None
    HAS_PENNYLANE = False

# Hard limits for qubit auto-sizing
_QUBIT_FLOOR = 4
_QUBIT_CEILING = 30  # 2^30 × 16 bytes = 16 GB state vector
_RAM_SAFETY_FACTOR = 0.5  # never consume more than 50% of free RAM

_BACKENDS = ("auto", "emulated", "pennylane", "ibm_aer", "ibm_qiskit")
_INSTALL = "Install with: pip install sc-neurocore[quantum-cognition]"
_IBM_TOKENS = ("SC_NEUROCORE_IBM_TOKEN", "QISKIT_IBM_TOKEN", "IBM_QUANTUM_TOKEN")
_SHOTS = 4096


def compute_max_qubits(safety_factor: float = _RAM_SAFETY_FACTOR) -> int:
    """Compute maximum PennyLane qubits that fit in available RAM.

    PennyLane ``default.qubit`` uses a dense state vector of shape
    ``(2**n_qubits,)`` with ``complex128`` (16 bytes per amplitude).
    This function reads available RAM and computes the largest qubit
    count that stays within the safety budget.

    Falls back to ``/proc/meminfo`` if ``psutil`` is unavailable
    (common on minimal containers).

    Parameters
    ----------
    safety_factor : float, default=_RAM_SAFETY_FACTOR
        Fraction of available RAM to allow, above 0 and at most 1. The default is a half.

    Returns
    -------
    int
        Maximum qubit count, clamped to [``_QUBIT_FLOOR``, ``_QUBIT_CEILING``].

    Raises
    ------
    ValueError
        ``safety_factor`` is no fraction above 0.
    """
    if not 0 < safety_factor <= 1:
        raise ValueError(f"safety_factor must be above 0 and at most 1, got {safety_factor}")
    avail_bytes = _get_available_ram()
    if avail_bytes <= 0:
        logger.warning("Cannot determine available RAM, using default %d qubits", _QUBIT_FLOOR)
        return _QUBIT_FLOOR

    usable = avail_bytes * safety_factor
    # state vector: 2^n × 16 bytes (complex128)
    if usable < 16:
        return _QUBIT_FLOOR
    max_n = int(math.log2(usable / 16.0))
    result = max(_QUBIT_FLOOR, min(max_n, _QUBIT_CEILING))
    logger.debug(
        "RAM auto-sizing: %.1f GB available, safety=%.0f%%, max_qubits=%d",
        avail_bytes / (1024**3),
        safety_factor * 100,
        result,
    )
    return result


def _get_available_ram() -> int:
    """Return available RAM in bytes, 0 when neither psutil nor ``/proc/meminfo`` tells it."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except (ImportError, AttributeError):
        pass
    try:
        text = Path("/proc/meminfo").read_text(encoding="ascii")
    except OSError:
        return 0
    found = re.search(r"^MemAvailable:\s+(\d+) kB$", text, re.MULTILINE)
    return int(found[1]) * 1024 if found else 0


def _load_tool(path: Path) -> ModuleType:
    """Load a module of the checkout's ``tools`` folder once and leave ``sys.path`` as it was."""
    loaded = sys.modules.get(path.stem)
    if loaded is not None and loaded.__file__ == str(path):
        return loaded
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    import_path = list(sys.path)
    try:
        SourceFileLoader(path.stem, str(path)).exec_module(module)
    finally:
        sys.path[:] = import_path  # a tool may add the sources of the checkout for its own runs
    sys.modules[path.stem] = module
    return module


def _posner_circuit_builder() -> Callable[..., Any]:
    """Return ``build_posner_circuit`` of ``tools/verify_ibm_heron.py``.

    The tool belongs to the source checkout and not to the wheel. Elsewhere a
    module of that name counts that the caller made importable.
    """
    tools = Path(__file__).resolve().parents[3] / "tools"
    if (tools / "verify_ibm_heron.py").is_file():
        # The tool imports its neighbour by name, and puts the folder on the path if it cannot
        _load_tool(tools / "orca_posner_hf.py")
        tool = _load_tool(tools / "verify_ibm_heron.py")
        return cast("Callable[..., Any]", tool.build_posner_circuit)
    for name in ("tools.verify_ibm_heron", "verify_ibm_heron"):
        with contextlib.suppress(ImportError):
            tool = importlib.import_module(name)
            return cast("Callable[..., Any]", tool.build_posner_circuit)
    raise ImportError(
        "Cannot import build_posner_circuit. It belongs to tools/verify_ibm_heron.py of the "
        "source checkout; run from a checkout or put its tools/ on the import path."
    )


class FisherPosnerQuantumBridge:
    """Bridge between SpinPoolMPS and quantum hardware / orchestrator.

    Backends:

    - ``"emulated"``: the synchronisation circuits are computed exactly with
      NumPy; there is no phase optimisation.
    - ``"pennylane"``: PennyLane simulates the circuits and gives the gradients
      of the phase optimisation, which can start from the phases of the
      scpn-phase-orchestrator.
    - ``"ibm_aer"``: shots of the local Aer simulator.
    - ``"ibm_qiskit"``: shots of a device of IBM Quantum. The environment names
      the token (``SC_NEUROCORE_IBM_TOKEN``, ``QISKIT_IBM_TOKEN`` or
      ``IBM_QUANTUM_TOKEN``), the channel (``SC_NEUROCORE_IBM_CHANNEL``,
      ``ibm_cloud`` when unset) and the instance (``SC_NEUROCORE_IBM_CRN`` or
      ``SC_NEUROCORE_IBM_INSTANCE``). The channel ``local`` is the client's own
      testing mode: it simulates a device model without an account. Without a
      token, or when the connection is refused, a ``RuntimeError`` says so.
    - ``"auto"``: PennyLane where it is installed, else the emulation.

    Parameters
    ----------
    n_qubits : int
        Number of qubits / spin sites.
    backend : str, default="auto"
        One of the backends above.
    seed : int | None, default=None
        Seed of the random phases from which an optimisation starts.

    Raises
    ------
    ImportError
        The package of the backend is not installed.
    ValueError
        ``n_qubits`` is below 1 or the backend is unknown.
    """

    def __init__(self, n_qubits: int, backend: str = "auto", seed: int | None = None) -> None:
        self.n_qubits = operator.index(n_qubits)
        if self.n_qubits < 1:
            raise ValueError(f"n_qubits must be >= 1, got {n_qubits}")
        if backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {', '.join(_BACKENDS)}, got {backend!r}")
        if backend == "auto":
            backend = "pennylane" if HAS_PENNYLANE else "emulated"

        self._backend = backend
        self._rng = np.random.default_rng(seed)
        self._ibm_service: Any = None
        self._hardware = False
        self.dev: Any = None

        if backend == "pennylane":
            if not HAS_PENNYLANE:
                raise ImportError(f"PennyLane is required for the 'pennylane' backend. {_INSTALL}")
            # Exact means draw nothing; the default would take a number from NumPy's shared generator
            self.dev = qml.device("default.qubit", wires=self.n_qubits, seed=None)
        elif backend == "ibm_qiskit":
            self._init_ibm_backend()
        elif backend == "ibm_aer":
            try:
                importlib.import_module("qiskit_aer")
            except ModuleNotFoundError as e:
                raise ImportError(
                    f"qiskit-aer is required for the 'ibm_aer' backend. {_INSTALL}"
                ) from e
        logger.info("FisherPosnerQuantumBridge: %s backend (%d qubits)", backend, self.n_qubits)

    def _init_ibm_backend(self) -> None:
        """Connect to IBM Quantum with the settings of the environment."""
        channel = os.environ.get("SC_NEUROCORE_IBM_CHANNEL") or "ibm_cloud"
        settings = {"channel": channel}
        if channel != "local":
            token = next((os.environ[name] for name in _IBM_TOKENS if os.environ.get(name)), "")
            if not token:
                raise RuntimeError(
                    f"backend='ibm_qiskit' requires {_IBM_TOKENS[0]}, {_IBM_TOKENS[1]}, "
                    f"or {_IBM_TOKENS[2]}. "
                    "Use backend='ibm_aer' explicitly for simulator runs."
                )
            settings["token"] = token
            instance = os.environ.get("SC_NEUROCORE_IBM_CRN") or os.environ.get(
                "SC_NEUROCORE_IBM_INSTANCE"
            )
            if instance:
                settings["instance"] = instance

        try:
            runtime = importlib.import_module("qiskit_ibm_runtime")
        except ModuleNotFoundError as e:
            raise ImportError(
                f"qiskit-ibm-runtime is required for the 'ibm_qiskit' backend. {_INSTALL}"
            ) from e
        try:
            self._ibm_service = runtime.QiskitRuntimeService(**settings)
        except Exception as e:
            raise RuntimeError(
                "Failed to connect to IBM Quantum. Check the token, the channel and the instance."
            ) from e
        self._hardware = channel != "local"

    @property
    def backend(self) -> str:
        """Active backend name."""
        return self._backend

    def execute_non_local_sync(self, entangle_pairs: list[tuple[int, int]]) -> np.ndarray[Any, Any]:
        """Execute non-local synchronisation via entanglement.

        Creates Bell pairs for the specified site pairs, one after the other from
        the state of zeros, and measures expectation values of PauliZ on all
        qubits. Pairs may share sites. The simulators give exact values, Aer and
        IBM Quantum the means of 4096 shots. A pair that does not name two
        different qubits is refused with a ``ValueError``, a run that fails on IBM
        Quantum ends with a ``RuntimeError``.

        Parameters
        ----------
        entangle_pairs : list[tuple[int, int]]
            Pairs of qubit indices to entangle.

        Returns
        -------
        np.ndarray[Any, Any]
            PauliZ expectation values for all qubits, shape (n_qubits,).
        """
        pairs = self._checked_pairs(entangle_pairs)
        if self._backend == "pennylane":
            return self._sync_pennylane(pairs)
        if self._backend == "emulated":
            return self._sync_emulated(pairs)

        from qiskit import QuantumCircuit

        circuit = QuantumCircuit(self.n_qubits, self.n_qubits)
        for control, target in pairs:
            circuit.h(control)
            circuit.cx(control, target)
        circuit.measure(range(self.n_qubits), range(self.n_qubits))
        return self._counts_to_expvals(self._run_qiskit(circuit, _SHOTS))

    def _checked_pairs(self, pairs: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
        """Return the pairs as integers, each of two different qubits of the bridge."""
        checked = []
        for pair in pairs:
            control, target = (operator.index(site) for site in pair)
            if control == target or not all(
                0 <= site < self.n_qubits for site in (control, target)
            ):
                raise ValueError(
                    f"a pair must name two different qubits from 0 to {self.n_qubits - 1}, "
                    f"got {(control, target)}"
                )
            checked.append((control, target))
        return checked

    def execute_posner_circuit(self, shots: int = 4096, **posner_kwargs: Any) -> dict[str, int]:
        """Run the 8-qubit Posner Hamiltonian circuit on Aer or IBM Quantum.

        Builds the full radical-pair Trotter circuit with
        ``build_posner_circuit()`` of ``tools/verify_ibm_heron.py``, which the
        source checkout holds, and returns raw bitstring counts. This is the
        physical model; :meth:`execute_non_local_sync` dispatches the Bell pairs
        of the cognitive layer.

        Parameters
        ----------
        shots : int, default=4096
            Number of measurement shots.
        **posner_kwargs : Any
            Forwarded to ``build_posner_circuit()`` (J, hf1, hf2, etc.).

        Returns
        -------
        dict[str, int]
            Bitstring counts of the run.

        Raises
        ------
        RuntimeError
            The backend runs no Qiskit circuits.
        ValueError
            ``shots`` is below 1.
        """
        if self._backend not in ("ibm_aer", "ibm_qiskit"):
            raise RuntimeError(
                "The Posner circuit requires backend='ibm_qiskit' or 'ibm_aer', "
                f"got {self._backend!r}"
            )
        if shots < 1:
            raise ValueError(f"shots must be >= 1, got {shots}")
        return self._run_qiskit(_posner_circuit_builder()(**posner_kwargs), shots)

    def _run_qiskit(self, circuit: Any, shots: int) -> dict[str, int]:
        """Run a measured circuit on Aer or IBM Quantum and return its bitstring counts."""
        from qiskit import transpile

        if self._backend == "ibm_aer":
            from qiskit_aer import AerSimulator

            simulator = AerSimulator()
            result = simulator.run(transpile(circuit, simulator), shots=shots).result()
            return cast("dict[str, int]", result.get_counts())
        try:
            from qiskit_ibm_runtime import SamplerV2

            # The size of the circuit counts, not that of the bridge: a Posner
            # circuit has 8 qubits or more
            device = self._ibm_service.least_busy(min_num_qubits=circuit.num_qubits)
            compiled = transpile(circuit, device, optimization_level=3)
            job = SamplerV2(mode=device).run([compiled], shots=shots)
            counts = job.result()[0].join_data().get_counts()
        except Exception as e:
            raise RuntimeError("The run on IBM Quantum failed.") from e
        logger.info("IBM Quantum job %s completed (%d shots)", job.job_id(), shots)
        return cast("dict[str, int]", counts)

    def _counts_to_expvals(self, counts: dict[str, int]) -> np.ndarray[Any, Any]:
        """Convert the counts of ``n_qubits`` classical bits to ⟨Z⟩ expectation values."""
        expvals = np.zeros(self.n_qubits, dtype=np.float64)
        for bitstring, count in counts.items():
            # Qiskit writes qubit 0 last; |0⟩→+1, |1⟩→-1
            bits = np.array([int(bit) for bit in reversed(bitstring)])
            expvals += (1 - 2 * bits) * count
        return expvals / sum(counts.values())

    def _sync_pennylane(self, pairs: list[tuple[int, int]]) -> np.ndarray[Any, Any]:
        """PennyLane Bell pair circuit → PauliZ expectations."""

        def circuit() -> list[Any]:
            for control, target in pairs:
                qml.Hadamard(wires=control)
                qml.CNOT(wires=[control, target])
            return [qml.expval(qml.PauliZ(i)) for i in range(self.n_qubits)]

        return np.asarray(qml.QNode(circuit, self.dev)(), dtype=np.float64)

    def _sync_emulated(self, pairs: list[tuple[int, int]]) -> np.ndarray[Any, Any]:
        """Compute the PauliZ expectations of the Bell pair circuit exactly.

        Hadamard and CNOT turn a product of Pauli operators into another one, so
        each measured Z is taken back through the circuit to the state of zeros.
        There a product with an X or a Y has the mean 0, one of Z alone its sign.
        """
        n = self.n_qubits
        x, z = np.zeros((n, n), dtype=bool), np.eye(n, dtype=bool)
        negative = np.zeros(n, dtype=bool)
        for control, target in reversed(pairs):
            # CNOT: X of the control spreads to the target, Z of the target to the control
            negative ^= x[:, control] & z[:, target] & ~(x[:, target] ^ z[:, control])
            x[:, target] ^= x[:, control]
            z[:, control] ^= z[:, target]
            # Hadamard: X and Z change places, Y changes its sign
            negative ^= x[:, control] & z[:, control]
            x[:, control], z[:, control] = z[:, control].copy(), x[:, control].copy()
        return np.where(x.any(axis=1), 0.0, np.where(negative, -1.0, 1.0))

    def optimize_phases(
        self,
        target_coherence: float,
        learning_rate: float = 0.05,
        n_steps: int = 1,
        initial_phases: np.ndarray[Any, Any] | None = None,
    ) -> np.ndarray[Any, Any] | None:
        """Optimise qubit phases towards target coherence.

        Each qubit is put into superposition and turned by its phase; its
        coherence is the X-basis expectation value. PennyLane gives the gradient
        of the squared distances of all qubits from the target. The other
        backends do not support gradient-based optimisation.

        Parameters
        ----------
        target_coherence : float
            Target X-basis expectation value, from -1 to 1.
        learning_rate : float, default=0.05
            Gradient descent step size.
        n_steps : int, default=1
            Number of gradient descent steps.
        initial_phases : np.ndarray[Any, Any] | None, default=None
            Phases to start from, shape (n_qubits,). ``None`` starts from random
            phases between 0 and pi.

        Returns
        -------
        np.ndarray[Any, Any] | None
            Optimised phase parameters, or None on a backend other than PennyLane.

        Raises
        ------
        ValueError
            The target lies outside -1 to 1, the step size is not finite, the
            number of steps is negative, or the phases do not fit the qubits.
        """
        if not -1 <= target_coherence <= 1:
            raise ValueError(f"target_coherence must lie from -1 to 1, got {target_coherence}")
        if not math.isfinite(learning_rate):
            raise ValueError(f"learning_rate must be finite, got {learning_rate}")
        if n_steps < 0:
            raise ValueError(f"n_steps must be >= 0, got {n_steps}")
        start = None if initial_phases is None else self._checked_phases(initial_phases)
        if self._backend != "pennylane":
            logger.debug("optimize_phases: skipped (%s backend)", self._backend)
            return None
        if start is None:
            start = self._rng.uniform(0, np.pi, self.n_qubits)

        def circuit(phi: Any) -> Any:
            qml.Hadamard(wires=0)
            qml.RZ(phi, wires=0)
            return qml.expval(qml.PauliX(0))

        # No gate joins two qubits here, so one wire holds them all, one after the other
        coherence = qml.QNode(circuit, qml.device("default.qubit", wires=1, seed=None))

        def cost(phi: Any) -> Any:
            return qml.numpy.sum((coherence(phi) - target_coherence) ** 2)

        gradient = qml.grad(cost)
        phases = qml.numpy.array(start, requires_grad=True)
        for _ in range(n_steps):
            phases = phases - learning_rate * gradient(phases)
        return np.asarray(phases, dtype=np.float64)

    def _checked_phases(self, phases: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
        """Return the phases as floats, one finite number for each qubit."""
        checked = np.asarray(phases, dtype=np.float64)
        if checked.shape != (self.n_qubits,) or not np.isfinite(checked).all():
            raise ValueError(
                f"phases must be {self.n_qubits} finite numbers, got an array of shape "
                f"{checked.shape}"
            )
        return checked

    def apply_orchestrator_bias(
        self,
        global_phases: np.ndarray[Any, Any],
        target_coherence: float,
        learning_rate: float = 0.2,
    ) -> np.ndarray[Any, Any] | None:
        """Combine global orchestrator phases with local optimisation.

        Accepts a phase vector from the scpn-phase-orchestrator
        (matching the ``QuantumControlBridge.export_artifact()`` format)
        and takes one step of :meth:`optimize_phases` from it.

        Parameters
        ----------
        global_phases : np.ndarray[Any, Any]
            Phase vector from the orchestrator, shape (n_qubits,).
        target_coherence : float
            Target coherence level.
        learning_rate : float, default=0.2
            Step size for local optimisation.

        Returns
        -------
        np.ndarray[Any, Any] | None
            Locally refined phase parameters, or None on a backend other than PennyLane.
        """
        logger.info("Applying orchestrator bias, target_coherence=%.3f", target_coherence)
        return self.optimize_phases(
            target_coherence, learning_rate=learning_rate, initial_phases=global_phases
        )

    def to_qpu_artifact_metadata(self) -> dict[str, Any]:
        """Produce metadata for QPUBridgeArtifact integration.

        Returns
        -------
        dict[str, Any]
            The bridge, its size, backend and tier. ``hardware`` is true only
            where the circuits run on a device of IBM Quantum.
        """
        return {
            "bridge_type": "FisherPosnerQuantumBridge",
            "n_qubits": self.n_qubits,
            "backend": self._backend,
            "hardware": self._hardware,
            "has_pennylane": HAS_PENNYLANE,
            "tier": "experimental",
        }

    def __repr__(self) -> str:
        """Return the number of qubits and the backend."""
        return f"FisherPosnerQuantumBridge(n_qubits={self.n_qubits}, backend={self._backend!r})"


__all__ = ["FisherPosnerQuantumBridge", "HAS_PENNYLANE", "compute_max_qubits"]
