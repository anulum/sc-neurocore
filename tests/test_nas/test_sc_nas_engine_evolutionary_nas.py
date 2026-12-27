# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the hardware search of bitstream networks

"""The search over neurons, models, lengths and decorrelators, through its public functions."""

from __future__ import annotations

import subprocess
import sys

import pytest

from sc_neurocore.nas.sc_nas_engine import (
    DecorrelationStrategy,
    EvolutionaryNAS,
    FPGAResourceBudget,
    NASObjective,
    NASReport,
    NeuronType,
    SCCandidate,
    pareto_front,
    run_nas,
)
from sc_neurocore.optimizer.sc_optimizer import HardwareBudget
from sc_neurocore.optimizer.surrogate_sc_optimizer import (
    SurrogateSCOptimizer,
    TargetHardwareProfile,
)


def _values(front: list[SCCandidate]) -> list[tuple[float, int, float]]:
    """Return accuracy, LUTs and power of the candidates."""
    return [(c.accuracy, c.total_luts, c.total_power_mw) for c in front]


def _optimiser(max_luts: int) -> SurrogateSCOptimizer:
    """Return the optimiser of the package for a target with these LUTs."""
    budget = HardwareBudget(max_luts=max_luts, max_power_mw=1e6)
    return SurrogateSCOptimizer(
        TargetHardwareProfile("bench", budget),
        decorrelators=("LFSR", "Sobol", "Halton"),
        modes=("SC", "Hybrid"),
    )


@pytest.mark.parametrize("seed", range(4))
def test_every_network_of_the_front_keeps_a_narrow_budget(seed: int) -> None:
    """None breaks a limit, also when hardly any of the first networks keeps them."""
    budget = FPGAResourceBudget(
        max_luts=3000, max_ffs=2000, max_bram_kb=16, max_dsp=0, max_power_mw=2.0
    )
    report = run_nas(budget=budget, population_size=20, num_generations=15, seed=seed)
    assert report.pareto_front
    for candidate in report.pareto_front:
        assert candidate.meets_budget(budget)
        assert candidate.excess == 0.0
        assert candidate.fitness == candidate.accuracy


def test_nothing_is_returned_when_nothing_fits() -> None:
    """A budget below the smallest network gives an empty front, not the least bad one."""
    report = run_nas(budget=FPGAResourceBudget(max_luts=10), population_size=6, num_generations=3)
    assert report.pareto_front == []
    assert report.best_accuracy == 0.0
    assert report.most_efficient is None
    assert report.search_history[-1]["best_fitness"] < report.search_history[-1]["best_accuracy"]
    assert "Most efficient" not in report.summary()


def test_the_front_holds_different_trade_offs() -> None:
    """No network of the front beats another one, and no two have the same values."""
    report = run_nas(population_size=30, num_generations=20, seed=1)
    values = _values(report.pareto_front)
    assert len(values) == len(set(values)) > 3
    assert values == sorted(values, key=lambda v: -v[0])
    for a in values:
        for b in values:
            assert a == b or a[0] > b[0] or a[1] < b[1] or a[2] < b[2]
    assert report.best_accuracy == values[0][0]
    assert report.most_efficient is not None
    assert report.most_efficient.total_luts == min(luts for _, luts, _ in values)


def test_a_layer_is_built_from_what_the_objective_allows() -> None:
    """Lengths, neuron models and decorrelators stay within the lists of the objective."""
    objective = NASObjective(
        min_bitstream_length=256,
        max_bitstream_length=512,
        allowed_neuron_types=[NeuronType.LIF, NeuronType.ADEX],
        allowed_decorrelators=[DecorrelationStrategy.SOBOL],
    )
    report = run_nas(objective, population_size=20, num_generations=10)
    layers = [layer for c in report.pareto_front for layer in c.layers]
    assert {layer.bitstream_length for layer in layers} <= {256, 512}
    assert {layer.neuron_type for layer in layers} <= {NeuronType.LIF, NeuronType.ADEX}
    assert {layer.decorrelation for layer in layers} == {DecorrelationStrategy.SOBOL}


def test_a_range_between_two_powers_of_two_gives_its_shortest_length() -> None:
    """No usual length lies between 300 and 400, so every layer has 300."""
    objective = NASObjective(min_bitstream_length=300, max_bitstream_length=400)
    report = run_nas(objective, population_size=8, num_generations=0)
    lengths = {layer.bitstream_length for c in report.pareto_front for layer in c.layers}
    assert lengths == {300}


def test_the_least_accuracy_decides_about_the_front() -> None:
    """Cheap networks below the limit are left out."""
    loose = run_nas(population_size=20, num_generations=10)
    strict = run_nas(NASObjective(min_accuracy=0.999), population_size=20, num_generations=10)
    assert min(c.accuracy for c in loose.pareto_front) < 0.999
    assert strict.pareto_front
    assert min(c.accuracy for c in strict.pareto_front) >= 0.999


_IN_A_PROCESS_OF_ITS_OWN = """
import sys
if sys.argv[1] == "without":
    sys.path = [p for p in sys.path if p]
    class Refuse:
        def find_spec(self, name, path=None, target=None):
            if name.partition(".")[0] == "sc_neurocore_engine":
                raise ModuleNotFoundError(name, name=name)
    sys.meta_path.insert(0, Refuse())
from sc_neurocore.nas.sc_nas_engine import run_nas
front = run_nas(population_size=30, num_generations=5, seed=3).pareto_front
print([c.fingerprint for c in front])
"""


def test_the_same_seed_gives_the_same_front_with_and_without_the_engine() -> None:
    """A population above 20 once used other random numbers when the Rust engine was installed."""
    fronts = {
        subprocess.run(
            [sys.executable, "-c", _IN_A_PROCESS_OF_ITS_OWN, engine],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        for engine in ("with", "without")
    }
    assert len(fronts) == 1


def test_the_history_follows_the_best_network() -> None:
    """One entry for each generation; the best fitness never falls."""
    report = run_nas(population_size=10, num_generations=12, seed=5)
    history = report.search_history
    assert [entry["generation"] for entry in history] == list(range(1, 13))
    fitness = [entry["best_fitness"] for entry in history]
    assert fitness == sorted(fitness)
    assert fitness[-1] == report.best_accuracy
    assert {entry["pop_size"] for entry in history} == {10}


def test_the_search_ends_early_when_nothing_gets_better() -> None:
    """The last generations are the ones without a gain that ``convergence_patience`` allows."""
    report = run_nas(population_size=10, num_generations=200, convergence_patience=3)
    fitness = [entry["best_fitness"] for entry in report.search_history]
    assert len(fitness) < 200
    assert len(set(fitness[-4:])) == 1


def test_the_search_ends_when_there_is_nothing_new_to_draw() -> None:
    """One model, one decorrelator and one length leave few networks; generations may be empty."""
    objective = NASObjective(
        min_bitstream_length=64,
        max_bitstream_length=64,
        allowed_neuron_types=[NeuronType.LIF],
        allowed_decorrelators=[DecorrelationStrategy.LFSR],
    )
    search = EvolutionaryNAS(objective, FPGAResourceBudget(), 4, 30, mutation_rate=0.0)
    front = search.search()
    assert len(search.history) == 30
    assert {layer.bitstream_length for c in front for layer in c.layers} == {64}


def test_a_second_search_begins_anew() -> None:
    """It may find the networks of the first one again and has a history of its own."""
    search = EvolutionaryNAS(NASObjective(), FPGAResourceBudget(), 30, 20)
    first = search.search()
    second = search.search()
    assert len(search.history) == 20
    assert search.history[0]["generation"] == 1
    assert {c.fingerprint for c in first} & {c.fingerprint for c in second}


def test_an_optimiser_estimates_the_accuracy() -> None:
    """The optimiser of the package chooses lengths; its mean accuracy is the one of the front."""
    report = run_nas(
        population_size=4, num_generations=1, surrogate_optimizer=_optimiser(max_luts=500_000)
    )
    assert report.pareto_front
    formula = run_nas(population_size=4, num_generations=1)
    assert report.best_accuracy != formula.best_accuracy
    assert all(0.9 <= c.accuracy <= 1.0 for c in report.pareto_front)


def test_an_optimiser_with_unknown_decorrelators_is_told_what_to_change() -> None:
    """The defaults of the optimiser include layers without a decorrelator, which no layer here has."""
    budget = HardwareBudget(max_luts=500_000, max_power_mw=1e6)
    optimiser = SurrogateSCOptimizer(TargetHardwareProfile("bench", budget))
    with pytest.raises(ValueError, match="give the optimiser decorrelators from"):
        run_nas(population_size=20, num_generations=0, surrogate_optimizer=optimiser)


def test_what_an_optimiser_cannot_build_is_no_result() -> None:
    """A target with ten LUTs has no setting for any layer, so the front is empty."""
    report = run_nas(
        population_size=4, num_generations=1, surrogate_optimizer=_optimiser(max_luts=10)
    )
    assert report.pareto_front == []


def test_a_report_describes_itself() -> None:
    """The summary counts the front and names the smallest network."""
    report = run_nas(population_size=10, num_generations=3)
    lines = report.summary().splitlines()
    assert report.wall_time_s > 0.0
    assert report.most_efficient is not None
    assert lines[1] == f"  Pareto front size: {len(report.pareto_front)}"
    assert lines[2] == f"  Best accuracy: {report.best_accuracy:.4f}"
    assert lines[4].startswith(f"  Most efficient: {report.most_efficient.total_luts} LUTs")


def test_an_empty_report_has_no_best_network() -> None:
    """Nothing found is an accuracy of zero and no network."""
    report = NASReport(pareto_front=[], search_history=[])
    assert report.best_accuracy == 0.0
    assert report.most_efficient is None


@pytest.mark.parametrize(("population", "generations"), [(0, 1), (4, -1)])
def test_a_search_needs_a_population_and_generations(population: int, generations: int) -> None:
    """An impossible size is refused before anything is drawn."""
    with pytest.raises(ValueError, match="population_size must be at least 1"):
        run_nas(population_size=population, num_generations=generations)


def test_the_budget_names_its_use() -> None:
    """The share of each resource is the use over the limit."""
    budget = FPGAResourceBudget(max_luts=1000, max_ffs=2000, max_bram_kb=100, max_dsp=50)
    assert budget.utilisation(luts=500, ffs=500, bram=25, dsp=25) == {
        "luts": 0.5,
        "ffs": 0.25,
        "bram": 0.25,
        "dsp": 0.5,
    }


def test_a_front_can_be_asked_for_other_values() -> None:
    """Accuracy and fitness count upwards, every other value downwards."""
    small = SCCandidate(layers=[], accuracy=0.9, total_luts=100, total_dsp=9)
    good = SCCandidate(layers=[], accuracy=0.95, total_luts=200, total_dsp=1)
    copy = SCCandidate(layers=[], accuracy=0.95, total_luts=200, total_dsp=1)
    assert pareto_front([small, good, copy]) == [good, small]
    assert pareto_front([small, good, copy], ("accuracy", "total_dsp")) == [good]
    assert pareto_front([small, good], ("total_luts",)) == [small]
