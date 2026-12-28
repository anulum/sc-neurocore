# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (native_solver) from former test_quantum_annealing_solvers_backends.py

"""Tests of the annealing solver on the engine: its reads, its configuration, its refusals."""

from __future__ import annotations

import pytest

from sc_neurocore.bridges import (
    annealing_backends as backends,
)
from sc_neurocore.bridges.quantum_annealing import (
    IsingModel,
    SimulatedAnnealer,
)
from tests.engine_requirement import require_engine
from tests.test_bridges.quantum_annealing_test_helpers import (
    spin_assignments,
    unsafe,
)


def _valid_native_result(size: int) -> dict[str, object]:
    """Return a complete two-sample native result."""
    first = [1 if index % 2 == 0 else -1 for index in range(size)]
    second = [-spin for spin in first]
    return {
        "best_spins": first,
        "best_energy": -3.0,
        "energies": [-3.0, -2.0],
        "samples": [first, second],
    }


def _chain(qubits: int) -> IsingModel:
    """Return a chain with alternating couplings, biases of its ends and an offset."""
    return IsingModel(
        h={0: 0.5, qubits - 1: -0.25},
        J={(index, index + 1): 0.75 if index % 2 else -1.0 for index in range(qubits - 1)},
        offset=0.5,
        n_qubits=qubits,
    )


def test_the_native_solver_reads_states_with_their_energies() -> None:
    """Every read is a state with its energy, and the best one is the ground state of the chain."""
    require_engine()
    model = _chain(12)
    result = SimulatedAnnealer(n_sweeps=200, seed=91, backend="rust").solve_ising(model, 20)
    assert result["backend"] == "rust"
    assert (result["n_sweeps"], result["num_reads"]) == (200, 20)
    assert len(result["samples"]) == len(result["energies"]) == 20
    for sample, energy in zip(result["samples"], result["energies"], strict=True):
        assert sorted(sample) == list(range(12))
        assert model.energy(sample, backend="python") == pytest.approx(energy, abs=1e-12)
    assert result["best_energy"] == min(result["energies"])
    assert result["best_spins"] in result["samples"]
    lowest = min(model.energy(state, backend="python") for state in spin_assignments(12))
    assert result["best_energy"] == pytest.approx(lowest, abs=1e-12)


def test_the_configuration_reaches_the_native_solver() -> None:
    """The bridge returns what the engine gives for the same model, schedule and seed."""
    require_engine()
    from sc_neurocore_engine.quantum import get_simulated_annealing

    model = _chain(12)
    result = SimulatedAnnealer(17, 0.2, 3.0, 91, backend="rust").solve_ising(model, 4)
    pairs = list(model.J)
    direct = get_simulated_annealing()(
        list(model.h),
        list(model.h.values()),
        [first for first, _ in pairs],
        [second for _, second in pairs],
        list(model.J.values()),
        12,
        0.5,
        n_sweeps=17,
        num_reads=4,
        beta_start=0.2,
        beta_end=3.0,
        seed=91,
    )
    assert result["energies"] == direct["energies"]
    assert [list(sample.values()) for sample in result["samples"]] == direct["samples"]
    assert list(result["best_spins"].values()) == direct["best_spins"]
    other = SimulatedAnnealer(17, 0.2, 3.0, 92, backend="rust").solve_ising(model, 4)
    assert other["samples"] != result["samples"]


@pytest.mark.parametrize(("qubits", "backend"), [(10, "python"), (11, "rust")])
def test_the_native_solver_takes_the_larger_models(qubits: int, backend: str) -> None:
    """Without a choice, models of more than ten qubits go to the engine."""
    require_engine()
    assert SimulatedAnnealer(n_sweeps=5).solve_ising(_chain(qubits), 1)["backend"] == backend


def test_an_energy_beyond_the_floats_is_refused() -> None:
    """Biases whose sum has no finite value do not give an infinite result."""
    require_engine()
    model = IsingModel(h=dict.fromkeys(range(12), 1e308), n_qubits=12)
    with pytest.raises(RuntimeError, match="non-finite energies"):
        SimulatedAnnealer(n_sweeps=3, backend="rust").solve_ising(model, 2)


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda result: result.update(best_spins="bad"), "best_spins"),
        (lambda result: result.update(best_spins=[1]), "best_spins"),
        (lambda result: result.update(samples="bad"), "samples"),
        (lambda result: result.update(samples=[[0] * 12]), "samples"),
        (lambda result: result.update(energies="bad"), "energies"),
        (lambda result: result.update(energies=[float("nan"), -2.0]), "non-finite"),
        (lambda result: result.update(samples=[[1] * 12], energies=[1.0, 2.0]), "mismatched"),
        (lambda result: result.update(best_energy=True), "best_energy"),
    ],
)
def test_native_solver_rejects_malformed_results(
    monkeypatch: pytest.MonkeyPatch,
    mutation: object,
    match: str,
) -> None:
    """Malformed native payloads cannot cross the Python boundary."""
    result = _valid_native_result(12)
    unsafe(mutation)(result)
    monkeypatch.setattr(backends, "HAS_RUST_QA", True)
    monkeypatch.setattr(backends, "_rust_simulated_annealing", lambda *args: result)
    with pytest.raises(RuntimeError, match=match):
        SimulatedAnnealer(backend="rust").solve_ising(IsingModel(h={0: 0.0}, n_qubits=12), 2)
