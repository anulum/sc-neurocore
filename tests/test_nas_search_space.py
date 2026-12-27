# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests for the space of an architecture search

"""Networks of a search space: drawn, changed, mixed and counted."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from sc_neurocore.nas import Architecture, SearchSpace


def _tiny() -> SearchSpace:
    """Return a space small enough to be drawn completely."""
    return SearchSpace(
        n_inputs=3,
        n_outputs=5,
        min_layers=1,
        max_layers=3,
        width_choices=[8, 16],
        neuron_choices=["StochasticLIFNeuron", "FixedPointLIFNeuron"],
        L_choices=[32],
        delay_choices=[0, 4],
    )


def _network(*widths: int, length: int = 64) -> Architecture:
    """Return a network with these widths."""
    return Architecture(
        n_inputs=3,
        layer_widths=list(widths),
        neuron_types=["StochasticLIFNeuron"] * len(widths),
        bitstream_lengths=[length] * len(widths),
        delay_ranges=[0] * len(widths),
    )


def _belongs(arch: Architecture, space: SearchSpace) -> bool:
    """Return whether the space holds the network."""
    return (
        space.min_layers <= arch.n_layers <= space.max_layers
        and arch.n_inputs == space.n_inputs
        and arch.layer_widths[-1] == space.n_outputs
        and set(arch.layer_widths[:-1]) <= set(space.width_choices)
        and set(arch.neuron_types) <= set(space.neuron_choices)
        and set(arch.bitstream_lengths) <= set(space.L_choices)
        and set(arch.delay_ranges) <= set(space.delay_choices)
    )


def test_the_default_space() -> None:
    """Up to three hidden layers, six widths, four neuron models, five lengths and five delays."""
    space = SearchSpace(n_inputs=64, n_outputs=10)
    assert (space.min_layers, space.max_layers) == (1, 4)
    assert space.space_size == 100 + 100**2 * 6 + 100**3 * 36 + 100**4 * 216


def test_random_networks_fill_the_space_and_the_size_counts_them() -> None:
    """Enough draws meet every network, no more and no fewer than ``space_size``."""
    space = _tiny()
    rng = np.random.RandomState(0)
    drawn = [space.random_architecture(rng) for _ in range(6000)]
    assert all(_belongs(arch, space) for arch in drawn)
    assert len({arch.genes for arch in drawn}) == space.space_size == 4 + 4**2 * 2 + 4**3 * 4


def test_a_change_touches_one_layer_and_stays_in_the_space() -> None:
    """One property differs, or one hidden layer more or less."""
    space = _tiny()
    rng = np.random.RandomState(1)
    kinds = set()
    for _ in range(2000):
        before = space.random_architecture(rng)
        genes = before.genes
        after = space.mutate(before, rng)
        assert before.genes == genes
        assert _belongs(after, space)
        if after.n_layers == before.n_layers:
            changed = [
                name
                for name in ("layer_widths", "neuron_types", "delay_ranges")
                if getattr(after, name) != getattr(before, name)
            ]
            assert len(changed) <= 1
            assert sum(a != b for a, b in zip(after.genes, genes, strict=True)) <= 1
            kinds.update(changed)
        else:
            longer, shorter = sorted((after.genes, genes), key=len, reverse=True)
            hidden = range(len(longer) - 1)
            assert any(longer[:i] + longer[i + 1 :] == shorter for i in hidden)
            kinds.add("add" if after.n_layers > before.n_layers else "remove")
    assert kinds == {"layer_widths", "neuron_types", "delay_ranges", "add", "remove"}


def test_changes_lead_from_any_network_to_every_other() -> None:
    """Nothing in the space is out of reach, whatever the search begins with."""
    space = _tiny()
    rng = np.random.RandomState(2)
    arch = space.random_architecture(rng)
    met = set()
    for _ in range(20000):
        arch = space.mutate(arch, rng)
        met.add(arch.genes)
    assert len(met) == space.space_size


def test_a_mixture_takes_each_layer_from_one_parent() -> None:
    """Over many draws every combination of two parents appears."""
    space = SearchSpace(n_inputs=3, n_outputs=5)
    rng = np.random.RandomState(3)
    a, b = _network(8, 16, 5, length=32), _network(64, 32, 5, length=256)
    children = [space.crossover(a, b, rng) for _ in range(200)]
    for child in children:
        for layer, one, other in zip(child.genes, a.genes, b.genes, strict=True):
            assert layer in (one, other)
    assert len({child.genes for child in children}) == 2**3


def test_parents_of_different_depth_are_refused() -> None:
    """The output of the shorter network has no partner in the longer one."""
    with pytest.raises(ValueError, match="parents have 2 and 3 layers"):
        SearchSpace(3, 5).crossover(_network(8, 5), _network(8, 16, 5), np.random.RandomState(0))


@pytest.mark.parametrize("depths", [(0, 2), (3, 2), (-1, -1)])
def test_a_space_needs_a_range_of_depths(depths: tuple[int, int]) -> None:
    """A network has at least its output layer."""
    with pytest.raises(ValueError, match="min_layers"):
        SearchSpace(3, 5, min_layers=depths[0], max_layers=depths[1])


@pytest.mark.parametrize(
    ("space", "name"),
    [
        (lambda: SearchSpace(3, 5, width_choices=[]), "width_choices"),
        (lambda: SearchSpace(3, 5, neuron_choices=[]), "neuron_choices"),
        (lambda: SearchSpace(3, 5, L_choices=[]), "L_choices"),
        (lambda: SearchSpace(3, 5, delay_choices=[]), "delay_choices"),
    ],
)
def test_a_space_needs_choices(space: Callable[[], SearchSpace], name: str) -> None:
    """An empty list of choices is named."""
    with pytest.raises(ValueError, match=f"{name} must not be empty"):
        space()
