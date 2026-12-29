# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Genomic distance in installations with and without the native core

"""Hold the genomic distance to one value with and without its native core.

The Python path used to reduce both genes and pairs with ``numpy.mean``.
Its summation order can change a species assignment at the threshold.
Run the same genomes through both installations and compare each result
with a scalar calculation in the documented order.
"""

from __future__ import annotations

import sysconfig
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tests.engine_requirement import require_engine
from tests.studio_linked_installation import linked_installation, run_in_installation

SOURCE = Path(__file__).resolve().parents[2] / "src"
CORE = "sc_neurocore.evo_substrate.evo_substrate_core"

PROGRAM = """
import json
import sys
from importlib import import_module
from importlib.util import find_spec
import numpy as np
from sc_neurocore.evo_substrate.genome import Genome
from sc_neurocore.evo_substrate.organism import Organism
from sc_neurocore.evo_substrate.speciation import assign_species, genomic_distance, population_diversity

rng = np.random.default_rng(20261228)
start = Genome().to_vector()
genomes = [Genome.from_vector(start * rng.uniform(0.5, 2.0, start.size)) for _ in range(40)]
pairs = [(a, b) for i, a in enumerate(genomes) for b in genomes[i:]]
# The two reduction orders fall on opposite sides of this pair's boundary.
first, second = genomes[0], genomes[6]
edge = 0.0
for x, y in zip(first.to_vector().tolist(), second.to_vector().tolist(), strict=True):
    edge += abs(x - y) / (abs(x) + abs(y) + 1e-10)
edge /= start.size
core = "sc_neurocore.evo_substrate.evo_substrate_core"
installed = find_spec(core) is not None
native_calls = []
if installed:
    distance = import_module(core).py_genomic_distance

    def observe(frame, event, function):
        if event == "c_call" and function is distance:
            native_calls.append(event)

    if sys.getprofile() is not None:
        raise RuntimeError("An existing profiler would obscure the call to the native core")
    sys.setprofile(observe)
    try:
        genomic_distance(first, second)
    finally:
        sys.setprofile(None)
print(json.dumps({
    "core": installed,
    "native_calls": len(native_calls),
    "vectors": [genome.to_vector().tolist() for genome in genomes],
    "distances": [genomic_distance(a, b) for a, b in pairs],
    "diversity": population_diversity([Organism(genome=g) for g in genomes]),
    "species": [
        len(assign_species([Organism(genome=first), Organism(genome=second)], threshold=limit))
        for limit in (edge, np.nextafter(edge, 1.0))
    ],
}))
"""


@pytest.fixture(scope="module", params=["python", "native"])
def answers(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> dict[str, Any]:
    """Return the answers of an installation without the native core, then of one with it.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Names the installation.
    tmp_path_factory : pytest.TempPathFactory
        Makes the folder of the installation without the extension.

    Returns
    -------
    dict[str, Any]
        What the program printed.
    """
    if request.param == "native":
        require_engine(CORE)
        native = run_in_installation(SOURCE, PROGRAM)
        assert native["core"] is True
        # A matching value alone would also pass if the extension were never called.
        assert native["native_calls"] == 1
        return native
    extension = f"evo_substrate/evo_substrate_core{sysconfig.get_config_var('EXT_SUFFIX')}"
    root = tmp_path_factory.mktemp("without_the_native_core")
    plain = run_in_installation(
        linked_installation(root, real_files=[], withheld=[extension]), PROGRAM
    )
    assert plain["core"] is False
    return plain


def _distance(a: list[float], b: list[float]) -> float:
    """Return the scale-invariant L1 distance, its terms added from the first gene to the last."""
    total = 0.0
    for x, y in zip(a, b, strict=True):
        total += abs(x - y) / (abs(x) + abs(y) + 1e-10)
    return total / len(a)


def test_the_distance_has_the_same_bits_in_both_installations(answers: dict[str, Any]) -> None:
    """Every distance equals the definition evaluated gene by gene, to the last bit."""
    vectors = answers["vectors"]
    expected = [_distance(a, b) for i, a in enumerate(vectors) for b in vectors[i:]]
    assert len(expected) == 820
    assert answers["distances"] == expected


def test_a_genome_on_the_threshold_starts_a_species(answers: dict[str, Any]) -> None:
    """A distance equal to the threshold separates two genomes, the next larger one joins them."""
    assert answers["species"] == [2, 1]


def test_population_diversity_averages_each_distinct_pair_once(answers: dict[str, Any]) -> None:
    """Both installations add pair distances in the row order used by the native core."""
    vectors = answers["vectors"]
    distances = [_distance(a, b) for i, a in enumerate(vectors) for b in vectors[i + 1 :]]
    assert len(distances) == 780
    total = 0.0
    for distance in distances:
        total += distance
    assert answers["diversity"] == total / len(distances)


def test_the_diversity_of_a_population_reads_one_genome_from_each_row() -> None:
    """Read a matrix by rows and refuse a column layout until it is converted."""
    diversity = require_engine(CORE).py_population_diversity
    population = np.random.default_rng(20261229).uniform(0.1, 2.0, (7, 12))
    rows = population.tolist()
    distances = [_distance(a, b) for i, a in enumerate(rows) for b in rows[i + 1 :]]
    total = 0.0
    for distance in distances:
        total += distance
    assert len(distances) == 21
    assert diversity(population) == total / 21
    by_columns = np.asfortranarray(population)
    with pytest.raises(ValueError, match="population must be C-contiguous"):
        diversity(by_columns)
    with pytest.raises(ValueError, match="population must be C-contiguous"):
        diversity(population[::2])
    assert diversity(np.ascontiguousarray(by_columns)) == total / 21
