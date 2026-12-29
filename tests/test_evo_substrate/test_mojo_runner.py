# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Mojo evolution through the compiled command
# Authored by Anulum Fortis & Arcane Sapience (protoscience@anulum.li)

"""Check a fresh Mojo process for every supplied evolution configuration."""

from __future__ import annotations

import json

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tests.test_evo_substrate.multilang_parity_support import RunEvolution

pytest_plugins = ["tests.test_evo_substrate.multilang_parity_support"]


def _minimal_cfg(cfg_json: str, seed: int, gens: int = 3) -> str:
    """Retain the small historical population and tune only the run dimensions."""
    return json.dumps(
        {
            **json.loads(cfg_json),
            "seed": seed,
            "pop_size": 8,
            "n_generations": gens,
            "hall_of_fame_size": 5,
        }
    )


def test_mojo_runner_produces_valid_schema(run_mojo: RunEvolution, cfg_json: str) -> None:
    """The top-level response must contain all collections and cumulative counters."""
    result = run_mojo(_minimal_cfg(cfg_json, seed=7))
    assert set(result) >= {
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


def test_mojo_runner_generation_count_matches_config(run_mojo: RunEvolution, cfg_json: str) -> None:
    """A five-generation run records five consecutive generations."""
    result = run_mojo(_minimal_cfg(cfg_json, seed=7, gens=5))
    assert [row["generation"] for row in result["stats_per_generation"]] == [1, 2, 3, 4, 5]


def test_mojo_runner_lineage_records_have_full_schema(
    run_mojo: RunEvolution, cfg_json: str
) -> None:
    """Record every birth with a generation and the established lineage fields."""
    result = run_mojo(_minimal_cfg(cfg_json, seed=7))
    assert len(result["lineage"]) == 8 + result["total_replications"]
    for record in result["lineage"]:
        assert set(record) >= {
            "genome_id",
            "parent_id",
            "generation",
            "mutation_type",
            "fitness",
        }


def test_mojo_runner_pareto_front_is_non_empty_on_default_fitness(
    run_mojo: RunEvolution, cfg_json: str
) -> None:
    """The front must contain a real member of the evaluated lineage."""
    result = run_mojo(_minimal_cfg(cfg_json, seed=7))
    assert result["pareto_front"]
    born = {row["genome_id"] for row in result["lineage"]}
    assert all(member["genome_id"] in born for member in result["pareto_front"])


def test_mojo_runner_genome_ids_are_12_hex_chars(run_mojo: RunEvolution, cfg_json: str) -> None:
    """Every returned genome has a twelve-digit hexadecimal identifier."""
    result = run_mojo(_minimal_cfg(cfg_json, seed=7))
    assert len(result["final_population"]) == 8
    for genome in result["final_population"]:
        assert len(genome["genome_id"]) == 12
        assert 0 <= int(genome["genome_id"], 16) < 2**48


def test_mojo_runner_is_deterministic_under_same_seed(
    run_mojo: RunEvolution, cfg_json: str
) -> None:
    """Reproduce actual offspring and distinguish them from another seed's children."""
    first = run_mojo(_minimal_cfg(cfg_json, seed=11))
    repeat = run_mojo(_minimal_cfg(cfg_json, seed=11))
    different = run_mojo(_minimal_cfg(cfg_json, seed=12))
    assert first["total_replications"] == 12
    assert first == repeat
    assert first["lineage"][:8] == different["lineage"][:8]
    assert first["lineage"][8:] != different["lineage"][8:]


def test_mojo_runner_counters_are_monotonic(run_mojo: RunEvolution, cfg_json: str) -> None:
    """Reconcile population changes, cumulative rejections and the final totals."""
    result = run_mojo(_minimal_cfg(cfg_json, seed=7, gens=5))
    population = 8
    rejected = 0
    replications = 0
    for stats in result["stats_per_generation"]:
        assert stats["safety_rejections"] >= rejected
        rejected = stats["safety_rejections"]
        population += stats["children"] - stats["killed"]
        replications += stats["children"]
        assert population == stats["population_size"]
    assert population == len(result["final_population"])
    assert replications == result["total_replications"] == len(result["lineage"]) - 8
    assert rejected == result["safety_rejected"]
    assert rejected + replications == result["safety_checked"]
