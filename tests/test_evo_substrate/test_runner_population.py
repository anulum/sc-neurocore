# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolution after reproduction and population loss

"""Compare the four real runners with populations whose outcomes can be derived by hand."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

JsonObject = dict[str, Any]
RunEvolution = Callable[[str], JsonObject]

pytest_plugins = ["tests.test_evo_substrate.multilang_parity_support"]


@pytest.fixture
def duplications(cfg_json: str) -> JsonObject:
    """Seed four identical genomes and force one duplication for each open position."""
    seed = json.loads(cfg_json)
    return {
        **seed,
        "pop_size": 4,
        "n_generations": 1,
        "crossover_prob": 0.0,
        "mutation": {
            **seed["mutation"],
            "point_rate": 0.0,
            "structural_rate": 0.0,
            "swap_rate": 0.0,
            "duplication_rate": 1.0,
        },
    }


def _shape(genome: JsonObject) -> tuple[int, int]:
    """Read the native topology structure or its flat command representation."""
    topology = genome.get("topology", genome)
    return topology["num_neurons"], topology["num_layers"]


def test_diversity_counts_pairs_of_survivors_and_offspring(
    evolve: RunEvolution, duplications: JsonObject
) -> None:
    """Two seeds and two duplicates form four mixed pairs out of six."""
    result = evolve(json.dumps(duplications))
    (stats,) = result["stats_per_generation"]
    assert [_shape(g) for g in result["final_population"]] == [(16, 2), (16, 2), (24, 3), (24, 3)]
    assert (stats["killed"], stats["children"], stats["population_size"]) == (2, 2, 4)
    mixed = (8.0 / (40.0 + 1e-10) + 1.0 / (5.0 + 1e-10)) / 19
    assert stats["diversity"] == pytest.approx(4 * mixed / 6, abs=1e-15)
    assert stats["mean_fitness"] == pytest.approx(0.67265625, abs=1e-15)
    assert stats["best_fitness"] == stats["mean_fitness"]
    assert (result["safety_checked"], result["safety_rejected"]) == (2, 0)
    assert len(result["hall_of_fame"]) == 1  # the seeds are equal
    assert all(genome["generation"] == 0 for genome in result["hall_of_fame"])
    assert len(result["lineage"]) == 6
    for record in result["lineage"][4:]:
        assert record["generation"] == 1
        assert record["parent_id"] == result["lineage"][0]["genome_id"]
        assert record["fitness"] == 0.0


def test_age_replaces_each_cohort_and_scores_only_the_living_parents(
    evolve: RunEvolution, duplications: JsonObject
) -> None:
    """After two replacements only the 36-neuron cohort pays the size penalty."""
    duplications.update(n_generations=3, max_age=1)
    result = evolve(json.dumps(duplications))
    first, second, third = result["stats_per_generation"]
    for stats in (first, second, third):
        assert (stats["killed"], stats["children"], stats["population_size"]) == (2, 2, 4)
    assert second["mean_fitness"] == pytest.approx(0.652734375, abs=1e-15)
    # 36 neurons, 4 layers and 388 connections cost 680 against a baseline of 206.
    score = 0.5 * 0.51125 + 0.3 * (1 - 146 / 1024) + 0.2 * 0.6
    expected = score - 0.1 * (680 / 206 - 2)
    assert third["mean_fitness"] == pytest.approx(expected, abs=1e-15)
    assert third["best_fitness"] == third["mean_fitness"]
    assert [_shape(g) for g in result["final_population"]] == [(36, 4)] * 2 + [(54, 5)] * 2
    assert [g["generation"] for g in result["final_population"]] == [2, 2, 3, 3]


def test_extinction_does_not_count_retired_parents_twice(
    evolve: RunEvolution, duplications: JsonObject
) -> None:
    """An entire cohort expires on the same generation as a full extinction."""
    duplications.update(max_age=0, stagnation_gens=1, extinction_kill_fraction=1.0)
    result = evolve(json.dumps(duplications))
    (stats,) = result["stats_per_generation"]
    assert (stats["killed"], stats["children"], stats["extinctions"]) == (4, 0, 1)
    assert result["final_population"] == []
    assert len(result["hall_of_fame"]) == 1  # the seeds are equal
    assert result["safety_checked"] == 0


def test_all_children_rejected_leave_vacancies_instead_of_retrying(
    evolve: RunEvolution, duplications: JsonObject
) -> None:
    """Each of two vacancies rejects exactly one oversized child per generation."""
    duplications["n_generations"] = 2
    duplications["safety_bounds"] = {**duplications["safety_bounds"], "max_neurons": 16}
    result = evolve(json.dumps(duplications))
    assert result["safety_checked"] == result["safety_rejected"] == 4
    assert result["total_replications"] == 0
    assert len(result["lineage"]) == 4
    assert all(record["mutation_type"] == "seed" for record in result["lineage"])
    assert [_shape(g) for g in result["final_population"]] == [(16, 2), (16, 2)]
    first, second = result["stats_per_generation"]
    assert (first["killed"], second["killed"]) == (2, 0)
    assert (first["safety_rejections"], second["safety_rejections"]) == (2, 4)
    for stats in (first, second):
        assert (stats["population_size"], stats["children"], stats["diversity"]) == (2, 0, 0.0)


@pytest.mark.parametrize("window", [1, 0])
def test_extinction_retains_evaluations_and_empty_generations(
    evolve: RunEvolution, duplications: JsonObject, window: int
) -> None:
    """One generation stagnates in a window of one and in one that began with the extinction."""
    duplications.update(n_generations=2, stagnation_gens=window, extinction_kill_fraction=1.0)
    result = evolve(json.dumps(duplications))
    assert result["final_population"] == []
    assert result["safety_checked"] == result["total_replications"] == 0
    assert result["extinction_count"] == 2
    assert (len(result["lineage"]), len(result["hall_of_fame"])) == (4, 1)
    assert all(_shape(genome) == (16, 2) for genome in result["hall_of_fame"])
    first, second = result["stats_per_generation"]
    assert (first["extinctions"], second["extinctions"]) == (1, 2)
    assert (first["killed"], second["killed"]) == (4, 0)
    for stats in (first, second):
        assert (stats["population_size"], stats["children"]) == (0, 0)
        assert stats["best_fitness"] == stats["mean_fitness"] == stats["diversity"] == 0.0


def test_crossovers_record_both_parents(evolve: RunEvolution, duplications: JsonObject) -> None:
    """Resolve every child to the same parent pair in the lineage and final population."""
    duplications["crossover_prob"] = 1.0
    result = evolve(json.dumps(duplications))
    assert result["total_replications"] == 2
    seed = result["lineage"][0]["genome_id"]
    parents = f"{seed}x{seed}"
    assert [child["parent_id"] for child in result["lineage"][4:]] == [parents, parents]
    assert [child["parent_id"] for child in result["final_population"][2:]] == [parents, parents]
    assert result["stats_per_generation"][0]["diversity"] == 0.0


def test_lone_parent_can_only_mutate(evolve: RunEvolution, duplications: JsonObject) -> None:
    """Without industrial selection a sole survivor cannot supply a second parent."""
    duplications.update(pop_size=3, elitism=0, industrial_mode=False, crossover_prob=1.0, max_age=0)
    result = evolve(json.dumps(duplications))
    assert [_shape(g) for g in result["final_population"]] == [(16, 2), (24, 3), (24, 3)]
    seed = result["lineage"][0]["genome_id"]
    assert [child["parent_id"] for child in result["lineage"][3:]] == [seed, seed]
    assert result["safety_checked"] == result["total_replications"] == 2


def test_large_sizes_cannot_wrap_and_bypass_the_safety_bounds(
    evolve: RunEvolution, cfg_json: str
) -> None:
    """Count rejections of very large neuron counts and bitstream lengths.

    Parameters
    ----------
    evolve : RunEvolution
        Public runner for the selected backend.
    cfg_json : str
        Shared starting configuration for the population.
    """
    config = json.loads(cfg_json)
    config.update(pop_size=4, industrial_mode=False, crossover_prob=0.0)
    config["fitness"].update(
        accuracy_bias=1e100, accuracy_neuron_coef=0.0, w_accuracy=1.0, w_energy=0.0, w_latency=0.0
    )
    config["mutation"].update(
        point_rate=0.05, point_sigma=1e100, structural_rate=0.0, duplication_rate=0.0, swap_rate=0.0
    )
    bounds = config["safety_bounds"]
    for seed, steps, rejected in ((25, 3, 1), (41, 4, 1), (17, 3, 3)):
        config.update(seed=seed, n_generations=steps)
        result = evolve(json.dumps(config, allow_nan=False))
        assert result["safety_rejected"] == rejected
        assert result["safety_checked"] == 2 * steps
        assert result["total_replications"] == 2 * steps - rejected
        for member in result["final_population"]:
            topology = member.get("topology", member)
            assert bounds["min_neurons"] <= topology["num_neurons"] <= bounds["max_neurons"]
            assert 1 <= topology["num_layers"] <= bounds["max_layers"]
            assert (
                bounds["min_bitstream"] <= topology["bitstream_length"] <= bounds["max_bitstream"]
            )


def test_offspring_must_fit_each_inclusive_bound(
    evolve: RunEvolution, duplications: JsonObject
) -> None:
    """Admit two duplicates at the limits and reject both just outside each one.

    Parameters
    ----------
    evolve : RunEvolution
        Public runner for the selected backend.
    duplications : JsonObject
        Seed population that produces two identical offspring.
    """
    bounds = duplications["safety_bounds"]
    exact = dict(
        min_neurons=24,
        max_neurons=24,
        max_layers=3,
        min_bitstream=256,
        max_bitstream=256,
        max_connectivity=0.3,
    )
    duplications["safety_bounds"] = {**bounds, **exact}
    accepted = evolve(json.dumps(duplications))
    assert (accepted["safety_checked"], accepted["safety_rejected"]) == (2, 0)
    assert [_shape(g) for g in accepted["final_population"]] == [(16, 2)] * 2 + [(24, 3)] * 2
    for name, limit in (
        ("min_neurons", 25),
        ("max_neurons", 23),
        ("max_layers", 2),
        ("min_bitstream", 257),
        ("max_bitstream", 255),
        ("max_connectivity", 0.29),
    ):
        duplications["safety_bounds"] = {**bounds, name: limit}
        result = evolve(json.dumps(duplications))
        assert result["safety_checked"] == result["safety_rejected"] == 2, name
        assert result["total_replications"] == 0, name
        assert len(result["lineage"]) == 4, name
        assert [_shape(g) for g in result["final_population"]] == [(16, 2)] * 2, name


def test_a_genome_stands_once_among_the_best(evolve: RunEvolution, cfg_json: str) -> None:
    """Survivors of many generations leave room in the hall and in the front."""
    settings = {"n_generations": 12, "hall_of_fame_size": 9}
    result = evolve(json.dumps({**json.loads(cfg_json), **settings}))
    for ranking in ("hall_of_fame", "pareto_front"):
        ids = [genome["genome_id"] for genome in result[ranking]]
        assert len(ids) == len(set(ids)) > 0
    assert len(result["hall_of_fame"]) == 9


def test_survivors_of_an_extinction_have_a_whole_window(
    evolve: RunEvolution, cfg_json: str
) -> None:
    """Without progress every third generation is an extinction, the others lose half."""
    seed = json.loads(cfg_json)
    mutation = {k: 0.0 if k.endswith("_rate") else v for k, v in seed["mutation"].items()}
    settings = {"n_generations": 7, "stagnation_gens": 3, "crossover_prob": 0.0, "max_age": 99}
    result = evolve(json.dumps({**seed, **settings, "mutation": mutation}))
    stats = result["stats_per_generation"]
    assert [s["extinctions"] for s in stats] == [0, 0, 1, 1, 1, 2, 2]
    killed = [s["killed"] for s in stats]
    assert killed[:2] == killed[3:5] == [8, 8]
    assert killed[2] == killed[5] > 12
