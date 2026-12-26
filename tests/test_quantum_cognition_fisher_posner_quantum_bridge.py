# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — quantum bridge of the cognition layer
"""Hold the quantum bridge to its circuits, on every backend that is installed.

The expected values come from the circuits themselves: a state vector of NumPy,
written here gate by gate, and closed forms of one qubit. Nothing takes the place
of a simulator; without its package a backend is tested for its refusal only.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sc_neurocore.quantum_cognition import (
    FisherPosnerQuantumBridge,
    GOTMBrain,
    compute_max_qubits,
)
from sc_neurocore.quantum_cognition.bridge_adapter import HAS_PENNYLANE
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter
from tools.host_limits import time_limit

_ROOT = Path(__file__).resolve().parents[1]
_HAS_AER = importlib.util.find_spec("qiskit_aer") is not None
_PENNYLANE = pytest.mark.skipif(not HAS_PENNYLANE, reason="PennyLane is not installed")
_AER = pytest.mark.skipif(not _HAS_AER, reason="Qiskit Aer is not installed")

Pairs = list[tuple[int, int]]


def _state_vector_means(n_qubits: int, pairs: Pairs) -> np.ndarray[Any, Any]:
    """Return the Z means after H and CNOT of each pair, from the full state vector."""
    state = np.zeros((2,) * n_qubits)
    state[(0,) * n_qubits] = 1.0
    for control, target in pairs:
        zero, one = np.take(state, 0, control), np.take(state, 1, control)
        # The axis of the target moves up by one when the control's axis before it is gone
        flipped = np.flip(zero - one, target - (target > control))
        state = np.stack([zero + one, flipped], control) / math.sqrt(2)
    weights = state**2
    return np.array(
        [np.take(weights, 0, i).sum() - np.take(weights, 1, i).sum() for i in range(n_qubits)]
    )


def _random_pairs(count: int) -> list[Pairs]:
    """Return lists of up to nine pairs among four qubits, sites and pairs repeated."""
    rng = np.random.default_rng(11)
    return [
        [(int(a), int(b)) for a, b in (rng.choice(4, 2, replace=False) for _ in range(length))]
        for length in rng.integers(0, 10, count)
    ]


def test_the_emulation_computes_the_circuit_exactly() -> None:
    """Pairs that share sites can leave a qubit in a certain state, zero or one."""
    bridge = FisherPosnerQuantumBridge(4, backend="emulated")
    assert bridge.dev is None
    seen = set()
    for pairs in _random_pairs(300):
        means = bridge.execute_non_local_sync(pairs)
        np.testing.assert_allclose(means, _state_vector_means(4, pairs), atol=1e-9)
        seen.update(means.tolist())
    assert seen == {-1.0, 0.0, 1.0}
    np.testing.assert_array_equal(bridge.execute_non_local_sync([(0, 1), (2, 3)]), np.zeros(4))
    np.testing.assert_array_equal(bridge.execute_non_local_sync([]), np.ones(4))


@_PENNYLANE
def test_pennylane_and_the_emulation_agree() -> None:
    """Both backends give the exact means of the same circuit."""
    emulated = FisherPosnerQuantumBridge(4, backend="emulated")
    simulated = FisherPosnerQuantumBridge(4, backend="pennylane")
    for pairs in _random_pairs(40):
        np.testing.assert_allclose(
            simulated.execute_non_local_sync(pairs),
            emulated.execute_non_local_sync(pairs),
            atol=1e-9,
        )


@_AER
def test_aer_measures_the_same_circuit() -> None:
    """Certain qubits read exactly, the others within six deviations of 4096 shots."""
    bridge = FisherPosnerQuantumBridge(4, backend="ibm_aer")
    for pairs in ([(0, 3), (0, 1), (3, 0)], [(0, 1), (0, 1), (0, 1)], [(2, 3)]):
        expected = _state_vector_means(4, pairs)
        means = bridge.execute_non_local_sync(pairs)
        certain = np.abs(expected) > 0.5
        np.testing.assert_array_equal(means[certain], np.round(expected[certain]))
        assert (np.abs(means - expected) < 6 / math.sqrt(4096)).all()


@pytest.mark.parametrize(
    "backend",
    ["emulated", pytest.param("pennylane", marks=_PENNYLANE), pytest.param("ibm_aer", marks=_AER)],
)
@pytest.mark.parametrize("pair", [(1, 1), (0, 4), (-1, 0)])
def test_a_pair_that_names_no_two_qubits_is_refused(backend: str, pair: tuple[int, int]) -> None:
    """Every backend gives the same answer, where a negative index counted from the end."""
    bridge = FisherPosnerQuantumBridge(4, backend=backend)
    with pytest.raises(ValueError, match="two different qubits from 0 to 3") as refusal:
        bridge.execute_non_local_sync([(0, 1), pair])
    assert str(refusal.value).endswith(f"got {pair}")


@_PENNYLANE
def test_every_qubit_reaches_the_target_coherence() -> None:
    """The coherence of a phase is its cosine; the descent brings all of them to the target."""
    bridge = FisherPosnerQuantumBridge(5, backend="pennylane", seed=3)
    phases = bridge.optimize_phases(0.6, learning_rate=0.4, n_steps=400)
    assert phases is not None
    np.testing.assert_allclose(np.cos(phases), 0.6, atol=1e-6)


@_PENNYLANE
def test_a_step_follows_the_gradient_from_the_given_phases() -> None:
    """One step from phi is phi + 2 rate (cos phi - target) sin phi, for each qubit alone."""
    bridge = FisherPosnerQuantumBridge(3, backend="pennylane")
    start = np.array([0.4, 1.3, 2.9])
    for target in (0.9, -0.2):
        expected = start + 2 * 0.2 * (np.cos(start) - target) * np.sin(start)
        stepped = bridge.apply_orchestrator_bias(start, target)
        assert stepped is not None
        np.testing.assert_allclose(stepped, expected, atol=1e-12)
    np.testing.assert_array_equal(start, [0.4, 1.3, 2.9])
    kept = bridge.optimize_phases(0.9, n_steps=0, initial_phases=start)
    assert kept is not None
    np.testing.assert_array_equal(kept, start)


@_PENNYLANE
def test_the_seed_gives_the_first_phases() -> None:
    """Two bridges with one seed start alike and leave NumPy's shared generator alone."""
    name, keys, position, *normal = np.random.get_state()
    first, again, other = (
        FisherPosnerQuantumBridge(3, backend="pennylane", seed=seed).optimize_phases(0.5)
        for seed in (7, 7, 8)
    )
    assert first is not None and again is not None and other is not None
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    left = np.random.get_state()
    np.testing.assert_array_equal(left[1], keys)
    assert (left[0], *left[2:]) == (name, position, *normal)


@_PENNYLANE
def test_many_qubits_need_no_joint_state() -> None:
    """No gate joins the qubits of the optimisation, so 200 of them are no obstacle."""
    phases = FisherPosnerQuantumBridge(200, backend="pennylane", seed=1).optimize_phases(
        0.3, learning_rate=0.4, n_steps=100
    )
    assert phases is not None
    np.testing.assert_allclose(np.cos(phases), 0.3, atol=1e-3)


def test_the_emulation_offers_no_optimisation() -> None:
    """The answer is None, and what does not fit is refused as with PennyLane."""
    bridge = FisherPosnerQuantumBridge(4, backend="emulated")
    assert bridge.optimize_phases(0.5) is None
    assert bridge.apply_orchestrator_bias(np.zeros(4), 0.5) is None


@pytest.mark.parametrize(
    ("target", "settings", "answer"),
    [
        (1.5, {}, "target_coherence must lie from -1 to 1, got 1.5"),
        (float("nan"), {}, "target_coherence must lie from -1 to 1, got nan"),
        (0.5, {"learning_rate": float("inf")}, "learning_rate must be finite, got inf"),
        (0.5, {"n_steps": -1}, "n_steps must be >= 0, got -1"),
        (
            0.5,
            {"initial_phases": np.zeros(3)},
            "phases must be 4 finite numbers, got an array of shape (3,)",
        ),
        (
            0.5,
            {"initial_phases": np.array([0, 1, 2, np.nan])},
            "phases must be 4 finite numbers, got an array of shape (4,)",
        ),
    ],
)
def test_an_optimisation_that_cannot_be_done_is_refused(
    target: float, settings: dict[str, Any], answer: str
) -> None:
    """The refusal does not depend on the backend."""
    with pytest.raises(ValueError) as refusal:
        FisherPosnerQuantumBridge(4, backend="emulated").optimize_phases(target, **settings)
    assert str(refusal.value) == answer


@_PENNYLANE
def test_the_brain_keeps_and_saves_the_phases_of_the_bridge(tmp_path: Path) -> None:
    """Each step goes on from the last one, so the coherence reaches the 0.8 that FOCUS asks for."""
    brain = GOTMBrain(n_neurons=4, bridge_backend="pennylane", seed=5)
    assert brain.get_learning_state()["bridge_coherence"] is None
    for _ in range(150):
        brain.process_content(np.full(4, 0.5), "FOCUS")
    after = brain.get_learning_state()["bridge_coherence"]
    assert after == pytest.approx(0.8, abs=1e-6)

    brain.save_state(str(tmp_path / "state.json"))
    resumed = GOTMBrain(n_neurons=4, bridge_backend="pennylane", seed=6)
    resumed.load_state(str(tmp_path / "state.json"))
    assert resumed.get_learning_state()["bridge_coherence"] == after
    # The free memory sets the number of qubits, so a state can come from a larger bridge
    state = json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))
    state["bridge_phases"].append(0.0)
    (tmp_path / "state.json").write_text(json.dumps(state), encoding="utf-8")
    resumed.load_state(str(tmp_path / "state.json"))
    assert resumed.bridge_phases is None
    brain.reset()
    assert brain.bridge_phases is None


@_PENNYLANE
def test_phases_that_are_no_numbers_leave_the_brain_as_it_was(tmp_path: Path) -> None:
    """The state is refused before any part of it is taken over."""
    brain = GOTMBrain(n_neurons=4, bridge_backend="pennylane", seed=5)
    brain.process_content(np.full(4, 0.5), "FOCUS")
    before, after = tmp_path / "before.json", tmp_path / "after.json"
    brain.save_state(str(before))
    state = json.loads(before.read_text(encoding="utf-8"))
    state["bridge_phases"][0] = "north"
    state["total_steps"] += 1
    damaged = tmp_path / "damaged.json"
    damaged.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(ValueError, match="could not convert string to float"):
        brain.load_state(str(damaged))
    brain.save_state(str(after))
    assert after.read_bytes() == before.read_bytes()


def test_a_brain_without_optimisation_takes_no_phases_from_a_state(tmp_path: Path) -> None:
    """The state may come from a brain on PennyLane; the emulation would show its phases and never move them."""
    brain = GOTMBrain(n_neurons=4, bridge_backend="emulated", seed=5)
    path = tmp_path / "state.json"
    brain.save_state(str(path))
    state = json.loads(path.read_text(encoding="utf-8"))
    state["bridge_phases"] = [0.0] * brain.bridge.n_qubits
    path.write_text(json.dumps(state), encoding="utf-8")
    brain.load_state(str(path))
    assert brain.get_learning_state()["bridge_coherence"] is None


def test_a_bridge_that_cannot_be_built_is_refused() -> None:
    """A mistyped backend was emulated and carried the wrong name on."""
    with pytest.raises(ValueError, match="n_qubits must be >= 1, got 0"):
        FisherPosnerQuantumBridge(0)
    with pytest.raises(ValueError, match="backend must be one of auto, .*, got 'pennylan'"):
        FisherPosnerQuantumBridge(4, backend="pennylan")


def test_the_metadata_names_the_backend_that_ran() -> None:
    """Without a device of IBM Quantum the metadata do not speak of hardware."""
    bridge = FisherPosnerQuantumBridge(4)
    assert bridge.backend == ("pennylane" if HAS_PENNYLANE else "emulated")
    assert bridge.to_qpu_artifact_metadata() == {
        "bridge_type": "FisherPosnerQuantumBridge",
        "n_qubits": 4,
        "backend": bridge.backend,
        "hardware": False,
        "has_pennylane": HAS_PENNYLANE,
        "tier": "experimental",
    }
    assert repr(bridge) == f"FisherPosnerQuantumBridge(n_qubits=4, backend={bridge.backend!r})"


def _tensors() -> list[dict[str, float]]:
    """Return the hyperfine tensors of three nuclei with chosen, round values."""
    return [{"Axx": 0.1 * k, "Ayy": 0.2 * k, "Azz": 0.3 * k} for k in (1, 2, 3)]


@_AER
def test_the_posner_circuit_runs_on_aer() -> None:
    """The counts are those of eight bits."""
    bridge = FisherPosnerQuantumBridge(2, backend="ibm_aer")
    counts = bridge.execute_posner_circuit(shots=64, hf1=_tensors(), hf2=_tensors(), n_trotter=1)
    assert sum(counts.values()) == 64
    assert {len(bits) for bits in counts} == {8}
    with pytest.raises(ValueError, match="shots must be >= 1, got 0"):
        bridge.execute_posner_circuit(shots=0)
    with pytest.raises(ValueError, match="Explicit Posner hyperfine tensors are required"):
        bridge.execute_posner_circuit()


_POSNER_IN_A_CHECKOUT = """
import json, sys
from sc_neurocore.quantum_cognition import FisherPosnerQuantumBridge

bridge = FisherPosnerQuantumBridge(2, backend="ibm_aer")
path, tools = list(sys.path), []
for _ in range(2):
    try:
        bridge.execute_posner_circuit()
    except ValueError as refusal:
        tools.append(sys.modules["verify_ibm_heron"])
print(json.dumps({"path": sys.path == path, "file": tools[0].__file__, "same": tools[0] is tools[1]}))
"""


@_AER
def test_a_new_process_loads_the_tool_of_the_checkout_once(tmp_path: Path) -> None:
    """The tool comes from its file, and the import path stays as it was.

    The sources are reached through a link, so the tool does not find their own folder on the path and adds it.
    """
    (tmp_path / "sources").symlink_to(_ROOT / "src")
    seen = subprocess.run(
        [sys.executable, "-c", _POSNER_IN_A_CHECKOUT],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(tmp_path / "sources")},
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(120),
    )
    tool = str(_ROOT / "tools" / "verify_ibm_heron.py")
    assert json.loads(seen.stdout) == {"path": True, "file": tool, "same": True}


def test_the_posner_circuit_needs_a_backend_for_it() -> None:
    """The refusal comes before anything is built."""
    with pytest.raises(RuntimeError, match="'ibm_qiskit' or 'ibm_aer', got 'emulated'"):
        FisherPosnerQuantumBridge(4, backend="emulated").execute_posner_circuit()


_POSNER_OUTSIDE_A_CHECKOUT = """
import json, sys
from sc_neurocore.quantum_cognition import FisherPosnerQuantumBridge

bridge = FisherPosnerQuantumBridge(2, backend="ibm_aer")
answers = []
for tools in (None, *sys.argv[1:]):
    if tools:
        sys.path.insert(0, tools)
    try:
        bridge.execute_posner_circuit()
    except (ImportError, ValueError) as refusal:
        answers.append(str(refusal).split(".")[0])
print(json.dumps({"answers": answers}))
"""


@_AER
def test_outside_a_checkout_the_tool_must_be_importable(tmp_path: Path) -> None:
    """An installed package names the missing tool and uses one the caller made importable."""
    source = linked_installation(
        tmp_path / "site", real_files=["quantum_cognition/bridge_adapter.py"]
    )
    seen = run_in_installation(source, _POSNER_OUTSIDE_A_CHECKOUT, str(_ROOT / "tools"))
    assert seen["answers"] == [
        "Cannot import build_posner_circuit",
        "Explicit Posner hyperfine tensors are required",
    ]


_WITHOUT_THE_PACKAGES = """
import json, os, resource
from sc_neurocore.quantum_cognition import FisherPosnerQuantumBridge, compute_max_qubits
from sc_neurocore.quantum_cognition.bridge_adapter import HAS_PENNYLANE

answers = {"auto": FisherPosnerQuantumBridge(2).backend, "flag": HAS_PENNYLANE}
os.environ["QISKIT_IBM_TOKEN"] = "no-token-of-anyone"
for backend in ("pennylane", "ibm_aer", "ibm_qiskit"):
    try:
        FisherPosnerQuantumBridge(2, backend=backend)
    except ImportError as refusal:
        answers[backend] = str(refusal)
answers["qubits"] = compute_max_qubits()
free = os.open(os.devnull, os.O_RDONLY)
os.close(free)
before = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (free, before[1]))
answers["unknown memory"] = compute_max_qubits()
resource.setrlimit(resource.RLIMIT_NOFILE, before)
print(json.dumps(answers))
"""


@pytest.mark.skipif(sys.platform != "linux", reason="the memory is read from Linux")
def test_an_installation_without_the_packages(tmp_path: Path) -> None:
    """Each backend names its package; the memory is read from the system itself."""
    python = reduced_interpreter(
        tmp_path / "python",
        withheld=["pennylane", "qiskit-aer", "qiskit-ibm-runtime", "psutil"],
    )
    seen = run_in_reduced_interpreter(python, _WITHOUT_THE_PACKAGES)
    install = "Install with: pip install sc-neurocore[quantum-cognition]"
    assert 4 <= seen.pop("qubits") <= 30
    assert seen == {
        "auto": "emulated",
        "flag": False,
        "pennylane": f"PennyLane is required for the 'pennylane' backend. {install}",
        "ibm_aer": f"qiskit-aer is required for the 'ibm_aer' backend. {install}",
        "ibm_qiskit": f"qiskit-ibm-runtime is required for the 'ibm_qiskit' backend. {install}",
        "unknown memory": 4,
    }


def test_the_number_of_qubits_follows_the_free_memory() -> None:
    """A fraction that leaves no amplitude gives the floor; what is no fraction is refused."""
    assert compute_max_qubits(1e-12) == 4
    assert 4 <= compute_max_qubits(0.1) <= compute_max_qubits(1.0) <= 30
    for factor in (0.0, -1.0, 1.5, float("nan")):
        with pytest.raises(ValueError, match="above 0 and at most 1") as refusal:
            compute_max_qubits(factor)
        assert str(refusal.value).endswith(f"got {factor}")


def test_ibm_quantum_needs_a_token() -> None:
    """Without one the backend is refused; it does not turn into a simulator."""
    settings = {k: v for k, v in os.environ.items() if "IBM" not in k}
    script = (
        "from sc_neurocore.quantum_cognition import FisherPosnerQuantumBridge\n"
        "try:\n    FisherPosnerQuantumBridge(2, backend='ibm_qiskit')\n"
        "except RuntimeError as refusal:\n    print(refusal)\n"
    )
    ended = subprocess.run(
        [sys.executable, "-c", script],
        env={**settings, "PYTHONPATH": str(_ROOT / "src")},
        capture_output=True,
        text=True,
        check=True,
        timeout=time_limit(120),
    )
    assert ended.stdout.strip() == (
        "backend='ibm_qiskit' requires SC_NEUROCORE_IBM_TOKEN, QISKIT_IBM_TOKEN, or "
        "IBM_QUANTUM_TOKEN. Use backend='ibm_aer' explicitly for simulator runs."
    )
