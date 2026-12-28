# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the architecture search

"""The architecture search: what it evaluates, which networks it returns and what it refuses."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from itertools import product

import numpy as np
import pytest

from sc_neurocore.energy import estimate
from sc_neurocore.energy.fpga_models import TARGETS
from sc_neurocore.nas import Architecture, NASResult, SearchSpace, nas


def _small_space(**choices: list[int]) -> SearchSpace:
    """Return a space of one or two layers with one neuron model and no delays."""
    return SearchSpace(
        n_inputs=2,
        n_outputs=2,
        min_layers=1,
        max_layers=2,
        width_choices=choices.get("widths", [8, 16, 32, 64]),
        neuron_choices=["StochasticLIFNeuron"],
        L_choices=choices.get("lengths", [32, 64, 128, 256]),
        delay_choices=choices.get("delays", [0]),
    )


#: Budgets that every network of the small space keeps.
UNLIMITED = {"max_luts": 10**9, "max_multipliers": 10**9}


def _score(arch: Architecture) -> float:
    """Give wide layers and long streams more, with a dip that no formula of the search knows."""
    width = sum(arch.layer_widths) / 66
    length = sum(math.log2(n) for n in arch.bitstream_lengths) / 16
    return 0.6 * width + 0.4 * length - (0.3 if 16 in arch.layer_widths else 0.0)


def _every_network(space: SearchSpace) -> list[tuple[float, float]]:
    """Return accuracy and energy of every network of a small space, without the search."""
    values = []
    for depth in range(space.min_layers, space.max_layers + 1):
        for widths in product(space.width_choices, repeat=depth - 1):
            for lengths in product(space.L_choices, repeat=depth):
                arch = Architecture(
                    n_inputs=space.n_inputs,
                    layer_widths=[*widths, space.n_outputs],
                    neuron_types=["StochasticLIFNeuron"] * depth,
                    bitstream_lengths=list(lengths),
                    delay_ranges=[0] * depth,
                )
                cost = estimate(
                    arch.layer_sizes, target="artix7", bitstream_length=int(np.mean(lengths))
                )
                values.append((_score(arch), cost.energy_per_inference_nj))
    return values


def _best(values: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return the values that no other one beats, by comparing each with each."""
    return sorted(
        {
            (acc, energy)
            for acc, energy in values
            if not any(a >= acc and e <= energy and (a > acc or e < energy) for a, e in values)
        },
        reverse=True,
    )


def _values(front: list[Architecture]) -> list[tuple[float, float]]:
    """Return accuracy and energy of the networks."""
    return [(arch.fitness_accuracy, arch.fitness_energy_nj) for arch in front]


@pytest.mark.parametrize("seed", range(5))
def test_the_search_finds_the_front_of_a_space_that_can_be_counted(seed: int) -> None:
    """The front equals the one of a comparison of every network with every other."""
    space = _small_space()
    result = nas(space, "artix7", 20, 15, **UNLIMITED, accuracy_fn=_score, seed=seed)
    assert _values(result.pareto_front) == _best(_every_network(space))


def test_the_search_finds_more_than_drawing_at_random() -> None:
    """A fifth of a space of 1024 networks holds most of the front when the search chooses it."""
    space = _small_space()
    space.min_layers = space.max_layers = 3
    whole = set(_best(_every_network(space)))
    chosen = drawn = 0
    for seed in range(8):
        search = nas(space, "artix7", 20, 9, **UNLIMITED, accuracy_fn=_score, seed=seed)
        chance = nas(space, "artix7", 200, 0, **UNLIMITED, accuracy_fn=_score, seed=seed)
        assert search.total_evaluations <= chance.total_evaluations == 200
        chosen += len(whole & set(_values(search.pareto_front)))
        drawn += len(whole & set(_values(chance.pareto_front)))
    assert space.space_size == 1024
    assert chosen >= 0.7 * 8 * len(whole)
    assert chosen > 1.5 * drawn


def test_every_network_is_evaluated_once() -> None:
    """The accuracy function sees no network twice, and the result counts its calls."""
    seen: Counter[object] = Counter()

    def accuracy(arch: Architecture) -> float:
        seen[arch.genes] += 1
        return _score(arch)

    result = nas(SearchSpace(4, 2), "artix7", 12, 6, accuracy_fn=accuracy)
    assert set(seen.values()) == {1}
    assert result.total_evaluations == len(result.all_evaluated) == len(seen) == 12 * (6 + 1)
    assert result.generations == 6


def test_the_search_ends_when_a_space_is_used_up() -> None:
    """A space of six networks gives six evaluations, however many are asked for."""
    space = _small_space(widths=[8], lengths=[32, 64])
    assert space.space_size == 6
    result = nas(space, "artix7", population_size=30, generations=3)
    assert result.total_evaluations == 6
    alone = _small_space(widths=[8], lengths=[32])
    alone.max_layers = 1
    assert nas(alone, "artix7", population_size=4, generations=2).total_evaluations == 1


def test_the_front_belongs_to_everything_that_was_evaluated() -> None:
    """Each network of the front is a trade-off of its own, the most accurate one first."""
    space = SearchSpace(8, 3)
    result = nas(space, "artix7", 20, 8, **UNLIMITED, accuracy_fn=_score, seed=3)
    front = _values(result.pareto_front)
    assert front == _best(_values(result.all_evaluated))
    assert result.best_accuracy() is result.pareto_front[0]
    assert result.best_efficiency() is result.pareto_front[-1]


def test_networks_of_equal_value_stand_in_the_front_once() -> None:
    """Delays change neither energy nor this accuracy, so the front does not repeat itself."""
    result = nas(_small_space(delays=[0, 1, 2, 4, 8]), "artix7", 20, 10, accuracy_fn=_score, seed=1)
    front = _values(result.pareto_front)
    assert len(set(front)) == len(front)
    assert len(set(_values(result.all_evaluated))) < len(result.all_evaluated)


def test_a_network_over_the_budget_keeps_its_accuracy_and_leaves_the_front() -> None:
    """The budget decides about the front and does not change what the function returned."""
    result = nas(_small_space(), "artix7", 10, 5, max_luts=3000, accuracy_fn=_score, seed=2)
    over = [arch for arch in result.all_evaluated if arch.fitness_luts > 3000]
    assert over
    assert all(arch.fitness_accuracy == _score(arch) for arch in result.all_evaluated)
    assert result.pareto_front
    assert max(arch.fitness_luts for arch in result.pareto_front) <= 3000


def test_the_multipliers_have_a_budget_of_their_own() -> None:
    """A network that has the look-up tables but not the multipliers leaves the front."""
    space = _small_space()
    all_of_the_device = nas(space, "artix7", 10, 8, accuracy_fn=_score, seed=2)
    over = [arch for arch in all_of_the_device.all_evaluated if arch.fitness_multipliers > 240]
    assert over
    assert all(arch.fitness_luts <= 63_400 for arch in over)
    assert max(arch.fitness_multipliers for arch in all_of_the_device.pareto_front) <= 240

    narrow = nas(space, "artix7", 10, 8, max_multipliers=100, accuracy_fn=_score, seed=2)
    assert narrow.pareto_front
    assert max(arch.fitness_multipliers for arch in narrow.pareto_front) <= 100


def test_the_search_finds_its_way_into_a_narrow_budget() -> None:
    """The first networks are all too large; smaller ones come from the smallest of them."""
    space = SearchSpace(16, 4, min_layers=4, max_layers=4)
    fits = 9000
    start = nas(space, "artix7", 10, 0, max_luts=fits, seed=0)
    assert start.pareto_front == []
    smallest = min(start.all_evaluated, key=lambda arch: arch.fitness_luts)
    assert start.summary().endswith(
        f"none fits into the budget; the smallest needs {smallest.fitness_luts} LUTs "
        f"and {smallest.fitness_multipliers} multipliers"
    )
    assert start.total_evaluations == 10
    result = nas(space, "artix7", 10, 30, max_luts=fits, seed=0)
    assert result.pareto_front
    assert max(arch.fitness_luts for arch in result.pareto_front) <= fits


def test_the_budget_is_that_of_the_target_when_none_is_given() -> None:
    """The largest networks do not fit into an ECP5 and are left out of its front."""
    device = TARGETS["ecp5"]
    result = nas(SearchSpace(64, 10, width_choices=[8, 256]), "ecp5", 20, 5)
    assert max(arch.fitness_luts for arch in result.all_evaluated) > device.total_luts
    assert max(arch.fitness_multipliers for arch in result.all_evaluated) > device.total_dsp
    assert result.pareto_front
    for arch in result.pareto_front:
        assert arch.fitness_luts <= device.total_luts
        assert arch.fitness_multipliers <= device.total_dsp


def test_the_same_seed_gives_the_same_result() -> None:
    """Two runs agree in every evaluated network; another seed gives others."""
    runs = [
        [arch.genes for arch in nas(SearchSpace(8, 3), "ecp5", 8, 4, seed=seed).all_evaluated]
        for seed in (7, 7, 8)
    ]
    assert runs[0] == runs[1]
    assert runs[0] != runs[2]


def test_without_a_function_size_and_length_count_as_accuracy() -> None:
    """Half of the stand-in is the number of weights, half the mean length of the streams."""
    space = SearchSpace(100, 50, max_layers=1, L_choices=[128])
    (arch, *_) = nas(space, "artix7", 3, 0).all_evaluated
    assert arch.fitness_accuracy == pytest.approx(0.5 * 5000 / 10000 + 0.5 * 128 / 256)


def test_a_result_describes_itself() -> None:
    """The summary counts, and names each network of the front."""
    result = nas(_small_space(), "ice40", 10, 2, accuracy_fn=_score)
    lines = result.summary().splitlines()
    assert lines[0] == f"NAS Result: 2 generations, {result.total_evaluations} evaluations"
    assert lines[1] == f"Pareto front: {len(result.pareto_front)} architectures"
    assert len(lines) == 2 + len(result.pareto_front)
    assert str(result.pareto_front[0].layer_widths) in lines[2]


def test_an_empty_front_has_no_best_network() -> None:
    """Nothing found is None, not an error."""
    result = NASResult(pareto_front=[], all_evaluated=[], generations=0, total_evaluations=0)
    assert result.best_accuracy() is None
    assert result.best_efficiency() is None


@pytest.mark.parametrize(
    ("search", "reason"),
    [
        (lambda space: nas(space, "ice41"), "Unknown target 'ice41'"),
        (lambda space: nas(space, population_size=0), "population_size"),
        (lambda space: nas(space, generations=-1), "generations"),
        (lambda space: nas(space, accuracy_fn=lambda _: math.nan), "accuracy_fn returned nan"),
    ],
)
def test_what_cannot_be_searched_is_refused(
    search: Callable[[SearchSpace], NASResult], reason: str
) -> None:
    """A wrong argument is named."""
    with pytest.raises(ValueError, match=reason):
        search(_small_space())
