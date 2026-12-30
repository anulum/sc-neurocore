# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Evolution runner output-schema parity tests

"""Validate the common result schema emitted by every evolution runner."""

from __future__ import annotations

from collections.abc import Callable
import json
import subprocess
from typing import Any

import pytest

pytest_plugins = ["tests.test_evo_substrate.multilang_parity_support"]

JsonObject = dict[str, Any]


def _assert_evolve_result_schema(result: JsonObject) -> None:
    """Reconcile all generations with the final population and recorded births."""
    assert set(result.keys()) >= {
        "final_population",
        "stats_per_generation",
        "hall_of_fame",
        "pareto_front",
        "lineage",
        "total_replications",
        "safety_checked",
        "safety_rejected",
        "extinction_count",
    }
    assert len(result["stats_per_generation"]) == 10
    size = 16
    born = 0
    rejected = 0
    extinct = 0
    for generation, row in enumerate(result["stats_per_generation"], start=1):
        assert row["generation"] == generation
        assert 0 <= row["killed"] <= size
        vacancies = 16 - (size - row["killed"])
        refusals = row["safety_rejections"] - rejected
        assert 0 <= refusals <= vacancies
        assert 0 <= row["children"] <= vacancies - refusals
        size += row["children"] - row["killed"]
        born += row["children"]
        assert row["population_size"] == size
        assert 0 <= row["diversity"] <= 1
        assert row["extinctions"] >= extinct
        rejected = row["safety_rejections"]
        extinct = row["extinctions"]
    assert len(result["final_population"]) == size <= 16
    assert born == result["total_replications"] == len(result["lineage"]) - 16
    assert extinct == result["extinction_count"]
    assert rejected == result["safety_rejected"]
    assert born + rejected == result["safety_checked"]
    assert len({g["genome_id"] for g in result["final_population"]}) > 1
    assert result["stats_per_generation"][-1]["diversity"] > 0
    earlier: dict[str, int] = {}
    for record in result["lineage"]:
        assert set(record.keys()) >= {
            "genome_id",
            "parent_id",
            "generation",
            "mutation_type",
            "fitness",
        }
        generation = record["generation"]
        if generation == 0:
            assert record["mutation_type"] == "seed"
        else:
            for parent in record["parent_id"].split("x"):
                assert earlier[parent] < generation
        earlier.setdefault(record["genome_id"], generation)
    for genome in result["final_population"]:
        assert genome["genome_id"] in earlier


def test_all_runners_agree_on_each_generation_and_the_parent_counts(
    rust_output: JsonObject,
    julia_output: JsonObject,
    go_output: JsonObject,
    mojo_output: JsonObject,
) -> None:
    """Check every birth, death and evaluation for the same ten-generation run."""
    reference = rust_output["stats_per_generation"]
    assert [row["generation"] for row in reference] == list(range(1, 11))
    for candidate in [julia_output, go_output, mojo_output]:
        for expected, actual in zip(reference, candidate["stats_per_generation"], strict=True):
            for field in (
                "population_size",
                "killed",
                "children",
                "safety_rejections",
                "extinctions",
                "best_fitness",
                "mean_fitness",
            ):
                assert actual[field] == expected[field], (actual["generation"], field)
            # Real-valued mutations can differ in the last digits across math libraries.
            assert actual["diversity"] == pytest.approx(expected["diversity"], abs=1e-10)
        for src, dst in zip(rust_output["lineage"], candidate["lineage"], strict=True):
            assert src["generation"] == dst["generation"]
            assert src["parent_id"].count("x") == dst["parent_id"].count("x")
        assert len(candidate["pareto_front"]) == len(rust_output["pareto_front"])


def test_rust_output_schema(rust_output: JsonObject) -> None:
    """Verify the Rust runner using its actual result."""
    _assert_evolve_result_schema(rust_output)


def test_julia_output_schema(julia_output: JsonObject) -> None:
    """Verify the Julia runner using its actual result."""
    _assert_evolve_result_schema(julia_output)


def test_go_output_schema(go_output: JsonObject) -> None:
    """Verify the Go runner using its actual result."""
    _assert_evolve_result_schema(go_output)


def test_mojo_output_schema(mojo_output: JsonObject) -> None:
    """Verify the Mojo runner using its actual result."""
    _assert_evolve_result_schema(mojo_output)


def test_non_finite_outputs_are_refused(cfg_json: str, evolve: Callable[[str], JsonObject]) -> None:
    """A failed run names its field and generation and emits no partial JSON.

    Parameters
    ----------
    cfg_json : str
        Industrial configuration used by all four runners.
    evolve : Callable[[str], JsonObject]
        Compiled runner that reads the JSON configuration.
    """
    config = json.loads(cfg_json)
    config.update(pop_size=4, n_generations=1, industrial_mode=False)
    fitness = config["fitness"]
    fitness.update(w_energy=0.0, w_latency=0.0)
    for bias, weight, coefficient, field in (
        (1e308, 2.0, 0.0, "best_fitness"),
        (-1e308, 2.0, 0.0, "mean_fitness"),
        (1e308, 1.0, 0.0, "mean_fitness"),
        # Zero times the overflowed accuracy produces NaN in the mean.
        (1e308, 0.0, 1e308, "mean_fitness"),
    ):
        fitness.update(accuracy_bias=bias, w_accuracy=weight, accuracy_neuron_coef=coefficient)
        with pytest.raises(subprocess.CalledProcessError) as failure:
            evolve(json.dumps(config, allow_nan=False))
        assert failure.value.stdout == ""
        assert f"non-finite {field} at generation 1" in failure.value.stderr

    fitness.update(accuracy_bias=1e100, w_accuracy=1.0, accuracy_neuron_coef=0.0)
    (stats,) = evolve(json.dumps(config, allow_nan=False))["stats_per_generation"]
    assert stats["best_fitness"] == stats["mean_fitness"] == 1e100

    config.update(crossover_prob=0.0)
    config["mutation"].update(
        point_rate=0.05, structural_rate=0.0, duplication_rate=0.0, swap_rate=0.0
    )
    # Some genes are omitted from compact reports. A later selection can
    # also remove the affected child. Both must preserve the first error.
    for seed, steps, sigma, bias, field, generation in (
        (43, 1, 1e306, 1e100, "genome", 1),
        (43, 4, 1e306, 1e100, "genome", 1),
        (2, 4, 1e308, 1e100, "genome", 1),
        (9, 4, 1e308, 1e100, "genome", 2),
        (17, 4, 1e306, 1e308, "mean_fitness", 1),
    ):
        config.update(seed=seed, n_generations=steps)
        config["mutation"]["point_sigma"] = sigma
        fitness["accuracy_bias"] = bias
        with pytest.raises(subprocess.CalledProcessError) as mutation:
            evolve(json.dumps(config, allow_nan=False))
        assert mutation.value.stdout == ""
        assert f"non-finite {field} at generation {generation}" in mutation.value.stderr
