# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Focused free-test suite (native_solver) from former test_quantum_annealing_solvers_backends.py

"""Tests of the annealing solver on the engine: its reads, its configuration, its refusals."""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.bridges.quantum_annealing import (
    IsingModel,
    SimulatedAnnealer,
)
from tests.engine_requirement import require_engine
from tests.studio_linked_installation import changed_installation, run_in_installation
from tests.test_bridges.quantum_annealing_test_helpers import (
    spin_assignments,
)


#: Replies that the engine never gives, each with the refusal that it must meet.
_DAMAGED_REPLIES = [
    ({"best_spins": "bad"}, "returned invalid best_spins"),
    ({"best_spins": [1]}, "returned invalid best_spins"),
    ({"samples": "bad"}, "returned invalid samples"),
    ({"samples": [[0] * 12]}, "returned invalid samples[0]"),
    ({"energies": "bad"}, "returned invalid energies"),
    ({"energies": [1e999, -2.0]}, "returned non-finite energies[0]"),
    ({"samples": [[1] * 12], "energies": [1.0, 2.0]}, "returned mismatched samples and energies"),
    ({"best_energy": True}, "returned invalid best_energy"),
]

#: The seed, which is the last argument of the engine, chooses the damage of its reply.
_FAULT = f"""
_sound_annealer, _damage = _rust_simulated_annealing, {[reply for reply, _ in _DAMAGED_REPLIES]!r}


def _rust_simulated_annealing(*arguments):
    reply, seed = dict(_sound_annealer(*arguments)), arguments[-1]
    return reply | (_damage[seed] if seed < len(_damage) else {{}})
""".replace("[inf,", "[float('inf'),")

_ANNEAL = """
import json, sys
from sc_neurocore.bridges.quantum_annealing import IsingModel, SimulatedAnnealer
answers = []
for seed in range(int(sys.argv[1])):
    solver = SimulatedAnnealer(n_sweeps=3, seed=seed, backend="rust")
    try:
        answers.append(solver.solve_ising(IsingModel(h={0: 0.0}, n_qubits=12), 2)["backend"])
    except RuntimeError as error:
        answers.append(str(error))
print(json.dumps({"answers": answers}))
"""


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


def test_a_damaged_reply_of_the_engine_is_refused(tmp_path: Path) -> None:
    """A reply that is no list of states with finite energies never becomes a result."""
    require_engine()
    source = changed_installation(tmp_path, "bridges/annealing_backends.py", _FAULT)
    seeds = len(_DAMAGED_REPLIES) + 1
    answers = run_in_installation(source, _ANNEAL, str(seeds))["answers"]
    assert answers == [f"native solver {refusal}" for _, refusal in _DAMAGED_REPLIES] + ["rust"]
