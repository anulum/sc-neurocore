# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Simultaneous events and physical mapping limits

"""Check all placement algorithms against physical device capacities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import Any, cast

import numpy as np
import pytest

from sc_neurocore.hardware import DeviceFamily, DeviceSpec, Mapper, get_device
from sc_neurocore.hardware.mapping import NeuronPlacement

MappingMethod = Callable[[np.ndarray[Any, Any], DeviceSpec], list[NeuronPlacement]]
METHODS = [Mapper().map_greedy, Mapper().map_balanced, Mapper().map_locality]


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(3,), (2, 3), (2, 2, 1), (0, 1)])
def test_non_square_adjacency_is_rejected(method: MappingMethod, shape: tuple[int, ...]) -> None:
    """Adjacency must be a two-dimensional square even when it contains no edges."""
    with pytest.raises(ValueError, match="square"):
        method(np.zeros(shape), get_device(DeviceFamily.LOIHI))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("field", ["cores", "neurons_per_core"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_capacity_is_rejected(method: MappingMethod, field: str, value: Any) -> None:
    """Both capacity dimensions must be positive integers, including empty graphs."""
    device = replace(get_device(DeviceFamily.LOIHI), **{field: value})
    with pytest.raises(ValueError, match=field):
        method(np.zeros((0, 0)), device)


@pytest.mark.parametrize("method", METHODS)
def test_over_capacity_graph_is_rejected(method: MappingMethod) -> None:
    """No layout may spill beyond the device's core or local-neuron range."""
    device = replace(get_device(DeviceFamily.LOIHI), cores=2, neurons_per_core=3)
    with pytest.raises(ValueError, match="capacity"):
        method(np.zeros((7, 7)), device)


@pytest.mark.parametrize("method", METHODS)
def test_empty_graph_has_an_empty_layout(method: MappingMethod) -> None:
    """A valid empty square graph consumes no cores and causes no division by zero."""
    assert method(np.zeros((0, 0)), get_device(DeviceFamily.LOIHI)) == []


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [1, 3, 4, 6])
def test_layout_at_and_below_capacity_has_unique_bounded_slots(
    method: MappingMethod, n: int
) -> None:
    """Every neuron occupies one valid slot, including exact device saturation."""
    device = replace(get_device(DeviceFamily.LOIHI), cores=2, neurons_per_core=3)
    adjacency = np.ones((n, n)) - np.eye(n)
    layout = method(adjacency, device)
    assert [p.neuron_id for p in layout] == list(range(n))
    slots = [(p.core_id, p.local_id) for p in layout]
    assert len(set(slots)) == n
    assert all(0 <= core < 2 and 0 <= local < 3 for core, local in slots)
    assert layout == method(adjacency, device)


@pytest.mark.parametrize("method", METHODS)
def test_numpy_integer_capacities_are_supported(method: MappingMethod) -> None:
    """NumPy integral specifications have the same physical limits as Python integers."""
    device = replace(
        get_device(DeviceFamily.LOIHI),
        cores=cast(int, np.int64(2)),
        neurons_per_core=cast(int, np.int64(2)),
    )
    assert len(method(np.zeros((4, 4)), device)) == 4


def test_locality_keeps_a_strongly_connected_pair_together() -> None:
    """Strong neighbours share a core without overflowing a full core."""
    adjacency = np.array(
        [[1.0, -3.0, 0.0, 0.0], [-3.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0], [0.0, 0.0, 2.0, 0.0]]
    )
    device = replace(get_device(DeviceFamily.LOIHI), cores=2, neurons_per_core=2)
    layout = Mapper().map_locality(adjacency, device)
    assert layout[0].core_id == layout[1].core_id
    assert layout[2].core_id == layout[3].core_id
    assert layout[0].core_id != layout[2].core_id
