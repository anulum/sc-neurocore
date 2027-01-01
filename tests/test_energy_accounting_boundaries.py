# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2027 Miroslav Šotek. All rights reserved.
# © Code 2020–2027 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Numerical boundaries and bounded memory

"""Verify physical fan-out costs, optional leakage and input count boundaries."""

from __future__ import annotations
from dataclasses import replace
from typing import Any
import pytest
from sc_neurocore.energy_accounting.accountant import EnergyAccountant, HardwareCostModel


def test_presynaptic_fanout_and_seconds_based_leakage() -> None:
    """Explicit presynaptic activity costs one synop per target and leakage uses pW times seconds."""
    cost = HardwareCostModel(
        "known",
        synop_pj=2.0,
        membrane_update_pj=3.0,
        spike_generation_pj=5.0,
        memory_read_pj=7.0,
        routing_pj=11.0,
        leakage_pw_per_neuron=13.0,
    )
    report = EnergyAccountant(cost).account(
        ["layer"], [(7, 3)], [2], 4, input_spike_counts=[5], dt_seconds=0.25
    )
    layer = report.layers[0]
    assert layer.n_synops == 15 and layer.n_membrane_updates == 12
    assert layer.leakage_energy_pj == 39.0
    assert layer.total_pj == 15 * 2 + 12 * 3 + 2 * 5 + 15 * 7 + 39
    assert report.leakage_energy_pj == 39.0 and not report.synops_estimated
    assert report.total_energy_pj == layer.total_pj + 22


def test_weight_writes_are_charged_when_they_are_given() -> None:
    """Learning costs one write for each weight it changes, in the layer that holds it."""
    accountant = EnergyAccountant(HardwareCostModel("known", memory_write_pj=3.0))
    activity: Any = (["a", "b"], [(7, 3), (3, 2)], [2, 1], 4)
    still = accountant.account(*activity, input_spike_counts=[5, 2])
    learning = accountant.account(*activity, input_spike_counts=[5, 2], weight_writes=[0, 20])
    assert [layer.n_weight_writes for layer in learning.layers] == [0, 20]
    assert learning.layers[0].memory_energy_pj == still.layers[0].memory_energy_pj
    assert learning.layers[1].memory_energy_pj == still.layers[1].memory_energy_pj + 60.0
    assert learning.total_energy_pj == pytest.approx(still.total_energy_pj + 60.0)
    with pytest.raises(ValueError, match="weight write length"):
        accountant.account(*activity, weight_writes=[1])
    with pytest.raises(ValueError, match="weight_writes must be a nonnegative integer"):
        accountant.account(*activity, weight_writes=[1, -1])


def test_legacy_activity_estimate_is_explicit_and_unchanged() -> None:
    """Old calls retain their uniform-rate estimate without adding an implicit time unit."""
    report = EnergyAccountant().account(["x"], [(7, 3)], [2], 4)
    assert report.layers[0].n_synops == 14 and report.synops_estimated
    assert report.leakage_energy_pj == 0.0


@pytest.mark.parametrize(
    "names,sizes,counts", [(["x"], [], [1]), ([], [(1, 1)], [1]), (["x"], [(1, 1)], [])]
)
def test_parallel_layer_lengths_must_match(
    names: list[str], sizes: list[tuple[int, int]], counts: list[int]
) -> None:
    """No layer or spike count may disappear through zip truncation."""
    with pytest.raises(ValueError, match="length"):
        EnergyAccountant().account(names, sizes, counts, 1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"spike_counts": [-1]},
        {"layer_sizes": [(-1, 2)]},
        {"layer_sizes": [(2, -1)]},
        {"n_timesteps": -1},
        {"spike_counts": [True]},
        {"input_spike_counts": []},
        {"input_spike_counts": [-1]},
        {"dt_seconds": -1.0},
        {"dt_seconds": float("nan")},
    ],
)
def test_invalid_accounting_inputs_are_rejected(kwargs: dict[str, Any]) -> None:
    """Negative, non-finite or mismatched activity must not create misleading energy."""
    args: dict[str, Any] = {
        "layer_names": ["x"],
        "layer_sizes": [(2, 2)],
        "spike_counts": [1],
        "n_timesteps": 1,
    }
    args.update(kwargs)
    with pytest.raises(ValueError):
        EnergyAccountant().account(**args)


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_negative_or_non_finite_costs_are_rejected(value: float) -> None:
    """A physical cost model cannot create negative or undefined energy totals."""
    with pytest.raises(ValueError):
        replace(HardwareCostModel("x"), synop_pj=value)


def test_invalid_hardware_type_is_rejected() -> None:
    """Only named or explicit physical hardware cost models are accepted."""
    invalid: Any = 42
    with pytest.raises(TypeError, match="hardware"):
        EnergyAccountant(invalid)


def test_empty_activity_and_zero_duration_are_valid() -> None:
    """An empty run has no implicit static or dynamic energy cost."""
    report = EnergyAccountant().account([], [], [], 0, input_spike_counts=[], dt_seconds=0.0)
    assert report.total_energy_pj == 0.0 and not report.synops_estimated
    assert "loihi2" in report.summary()


def test_mutated_cost_models_are_revalidated_before_accounting() -> None:
    """Mutable model values cannot bypass nonnegative-cost validation after construction."""
    model = HardwareCostModel("custom")
    accountant = EnergyAccountant(model)
    model.synop_pj = -1.0
    with pytest.raises(ValueError, match="synop_pj"):
        accountant.account(["x"], [(1, 1)], [1], 1)
