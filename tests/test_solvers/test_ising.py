# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the StochasticIsingGraph solver

"""Tests for the StochasticIsingGraph solver."""

import os
import time
from itertools import product
from typing import Any

import numpy as np
import pytest

from sc_neurocore.solvers.ising import StochasticIsingGraph
from tests.performance_guard import assert_load_tolerant_throughput


def _perf_enabled() -> bool:
    return os.environ.get("SC_NEUROCORE_PERF") == "1"


def _make_solver(num_spins: int = 4, seed: int = 0) -> StochasticIsingGraph:
    """Build a problem without couplings from a seeded global generator."""
    np.random.seed(seed)
    J = np.zeros((num_spins, num_spins))
    h = np.zeros(num_spins)
    return StochasticIsingGraph(num_spins=num_spins, J=J, h=h, temperature=1.0, anneal_rate=0.9)


def test_ising_initial_shapes() -> None:
    """Spins and matrices should have correct shapes."""
    solver = _make_solver(num_spins=5)
    assert solver.spins.shape == (5,)
    assert solver.bipolar_spins.shape == (5,)


def test_ising_get_energy_zero_for_zero_J_h() -> None:
    """Energy should be zero when J and h are zero."""
    solver = _make_solver(num_spins=3)
    assert np.isclose(solver.get_energy(), 0.0)


def test_ising_step_returns_energy() -> None:
    """One step should return a float energy value."""
    solver = _make_solver(num_spins=3)
    energy = solver.step()
    assert isinstance(energy, float)


def test_ising_temperature_anneals() -> None:
    """Temperature should decrease by anneal_rate each step."""
    solver = _make_solver(num_spins=3)
    t0 = solver.temperature
    _ = solver.step()
    assert np.isclose(solver.temperature, t0 * solver.anneal_rate)


def test_ising_spins_binary() -> None:
    """Spins should remain in {0,1}."""
    solver = _make_solver(num_spins=4)
    _ = solver.step()
    assert set(np.unique(solver.spins).tolist()) <= {0, 1}


def test_ising_bipolar_spins_values() -> None:
    """Bipolar spins should be in {-1,1}."""
    solver = _make_solver(num_spins=4)
    assert set(np.unique(solver.bipolar_spins).tolist()) <= {-1, 1}


def test_ising_config_length() -> None:
    """get_config should return correct length."""
    solver = _make_solver(num_spins=6)
    cfg = solver.get_config()
    assert cfg.shape == (6,)


def test_ising_determinism_with_seed() -> None:
    """Same numpy seed should yield same initial spins."""
    solver_a = _make_solver(num_spins=4, seed=10)
    solver_b = _make_solver(num_spins=4, seed=10)
    assert np.array_equal(solver_a.spins, solver_b.spins)


def test_ising_nonzero_bias_affects_energy() -> None:
    """Nonzero h should contribute to energy."""
    np.random.seed(0)
    J = np.zeros((3, 3))
    h = np.array([0.1, 0.0, -0.2])
    solver = StochasticIsingGraph(num_spins=3, J=J, h=h, temperature=1.0, anneal_rate=1.0)
    energy = solver.get_energy()
    assert energy != 0.0


def _energies(J: np.ndarray, h: np.ndarray) -> dict[tuple[int, ...], float]:
    """Give the energy of every configuration, summed pair by pair."""
    size = len(h)
    return {
        spins: -sum(J[i, j] * spins[i] * spins[j] for i in range(size) for j in range(i + 1, size))
        - sum(h[i] * spins[i] for i in range(size))
        for spins in product((-1, 1), repeat=size)
    }


def _problem(size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw couplings of both signs and biases."""
    rng = np.random.default_rng(seed)
    upper = np.triu(rng.normal(size=(size, size)), 1)
    return upper + upper.T, rng.normal(size=size) * 0.3


def test_alternating_spins_of_a_chain_align() -> None:
    """Every start of a ferromagnetic chain reaches the lowest energy.

    Flipping all spins at once kept the alternating chain at the highest energy.
    """
    chain = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    for seed in range(40):
        graph = StochasticIsingGraph(3, chain, temperature=5.0, anneal_rate=0.95, seed=seed)
        for _ in range(200):
            energy = graph.step()
        assert energy == -2.0
        assert len(set(graph.get_config().tolist())) == 1


@pytest.mark.parametrize("seed", range(6))
def test_solve_finds_the_ground_state(seed: int) -> None:
    """Compare with all 256 configurations of a problem with frustrated couplings."""
    J, h = _problem(8, seed)
    energies = _energies(J, h)
    graph = StochasticIsingGraph(8, J, h, temperature=5.0, anneal_rate=0.98, seed=seed)
    solution = graph.solve(400)
    spins = tuple(int(2 * bit - 1) for bit in solution)
    assert energies[spins] == pytest.approx(min(energies.values()))
    assert graph.get_energy() == pytest.approx(energies[spins])
    np.testing.assert_array_equal(solution, graph.get_config())
    solution[0] = 1 - solution[0]
    assert np.array_equal(graph.bipolar_spins, 2 * graph.spins - 1)


def test_solve_returns_the_best_configuration_of_all_steps() -> None:
    """At a constant high temperature the last configuration is rarely the best one."""
    J, h = _problem(6, 1)
    graph = StochasticIsingGraph(6, J, h, temperature=50.0, anneal_rate=1.0, seed=2)
    walker = StochasticIsingGraph(6, J, h, temperature=50.0, anneal_rate=1.0, seed=2)
    met = [walker.get_energy(), *(walker.step() for _ in range(30))]
    graph.solve(30)
    assert min(met) < met[-1]
    assert graph.get_energy() == min(met)
    assert np.array_equal(graph.bipolar_spins, 2 * graph.spins - 1)


def test_a_constant_temperature_gives_the_boltzmann_distribution() -> None:
    """The share of each configuration follows its energy."""
    J, h = _problem(3, 4)
    energies = _energies(J, h)
    weights = {spins: np.exp(-energy / 1.5) for spins, energy in energies.items()}
    graph = StochasticIsingGraph(3, J, h, temperature=1.5, anneal_rate=1.0, seed=5)
    counts = dict.fromkeys(energies, 0)
    for _ in range(20_000):
        graph.step()
        counts[tuple(graph.bipolar_spins.tolist())] += 1
    total = sum(weights.values())
    for spins, weight in weights.items():
        assert counts[spins] / 20_000 == pytest.approx(weight / total, abs=0.02)


def test_spins_without_coupling_are_independent() -> None:
    """All configurations of free spins are equally frequent, not only a start and its negative."""
    graph = StochasticIsingGraph(3, np.zeros((3, 3)), anneal_rate=1.0, seed=6)
    counts = dict.fromkeys(product((0, 1), repeat=3), 0)
    for _ in range(8_000):
        graph.step()
        counts[tuple(graph.spins.tolist())] += 1
    assert all(count == pytest.approx(1_000, abs=150) for count in counts.values())


def test_the_number_of_steps_may_be_zero_but_not_negative() -> None:
    """Without a step the start is the best configuration."""
    J, h = _problem(4, 2)
    graph = StochasticIsingGraph(4, J, h, seed=3)
    start = graph.get_config().copy()
    np.testing.assert_array_equal(graph.solve(0), start)
    with pytest.raises(ValueError, match="n_steps must be >= 0, got -1"):
        graph.solve(-1)


def test_rounding_in_the_couplings_is_taken() -> None:
    """A matrix that is symmetric but for rounding counts as its symmetric part."""
    J, _ = _problem(4, 2)
    uneven = J.copy()
    uneven[0, 1] += 1e-12
    uneven[2, 3] = 0.0
    uneven[3, 2] = 1e-17
    graph = StochasticIsingGraph(4, uneven, seed=3)
    np.testing.assert_array_equal(graph.J, graph.J.T)
    np.testing.assert_allclose(graph.J, uneven, atol=1e-11)


def test_the_search_goes_on_when_the_temperature_has_run_out() -> None:
    """A temperature that fell to zero accepts no increase and raises no error."""
    J, h = _problem(5, 7)
    graph = StochasticIsingGraph(5, J, h, temperature=1e-300, anneal_rate=1e-10, seed=1)
    energies = [graph.step() for _ in range(20)]
    assert graph.temperature == 0.0
    assert energies == sorted(energies, reverse=True)


def test_the_seed_or_the_global_generator_fixes_a_run() -> None:
    """The start and the steps repeat, and the bias may be left out."""
    J, _ = _problem(6, 3)

    def run(seed: int | None) -> list[float]:
        graph = StochasticIsingGraph(6, J, temperature=3.0, seed=seed)
        return [graph.get_energy(), *(graph.step() for _ in range(10))]

    assert run(8) == run(8) != run(9)
    np.random.seed(11)
    first = run(None)
    np.random.seed(11)
    assert run(None) == first


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"J": np.zeros((2, 3))}, r"J must have shape \(2, 2\)"),
        ({"h": np.zeros(3)}, r"h must have shape \(2,\)"),
        ({"h": np.array([0.0, np.nan])}, "finite values only"),
        ({"J": np.array([[0.0, np.inf], [np.inf, 0.0]])}, "finite values only"),
        ({"J": np.array([[0.0, 1.0], [2.0, 0.0]])}, "symmetric with a zero diagonal"),
        ({"J": np.eye(2)}, "symmetric with a zero diagonal"),
        ({"temperature": 0.0}, "temperature must be"),
        ({"temperature": np.inf}, "temperature must be"),
        ({"anneal_rate": 0.0}, "anneal_rate must be"),
        ({"anneal_rate": 1.01}, "anneal_rate must be"),
    ],
)
def test_a_problem_without_meaning_is_refused(change: dict[str, Any], message: str) -> None:
    """Each value is named before a spin is drawn."""
    problem: dict[str, Any] = {"num_spins": 2, "J": np.zeros((2, 2))}
    with pytest.raises(ValueError, match=message):
        StochasticIsingGraph(**(problem | change))


@pytest.mark.skipif(not _perf_enabled(), reason="Set SC_NEUROCORE_PERF=1 to enable perf checks.")
def test_ising_perf_small() -> None:
    """Benchmark a small number of Ising steps."""
    solver = _make_solver(num_spins=32)
    start = time.perf_counter()
    for _ in range(50):
        _ = solver.step()
    elapsed = time.perf_counter() - start
    assert_load_tolerant_throughput(
        label="Ising stepping run",
        observed_per_second=1.0 / elapsed,
        strict_minimum_per_second=1.0 / 3.0,
    )
