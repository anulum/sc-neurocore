# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — SC Compte network specification contracts

"""Focused identity, topology, protocol, and statistics tests for the SC mod."""

from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

import numpy as np
import pytest

from sc_neurocore.network import (
    SCCompteCellSpec,
    SCCompteProtocolSpec,
    SCCompteWMNetworkSpec,
    circular_displacement_deg,
    circular_distance_deg,
    summarize_activity,
)


def test_identity_and_population_are_fixed() -> None:
    """The name and the two population sizes of the network cannot change."""
    spec = SCCompteWMNetworkSpec()
    assert spec.identity == "SC-COMPTE-WM-NETWORK"
    assert spec.n_excitatory == 2048
    assert spec.n_inhibitory == 512
    assert spec.n_cells == 2560
    with pytest.raises(ValueError, match="fixed"):
        replace(spec, n_excitatory=2047)


def test_preferred_cues_uniformly_cover_each_ring() -> None:
    """The preferred angles start at 0 degrees and have one distance."""
    spec = SCCompteWMNetworkSpec()
    exc = spec.preferred_angles_deg("excitatory")
    inh = spec.preferred_angles_deg("inhibitory")
    assert exc.shape == (2048,)
    assert inh.shape == (512,)
    assert exc[0] == 0.0
    assert exc[-1] == pytest.approx(360.0 - 360.0 / 2048)
    assert np.diff(exc) == pytest.approx(np.full(2047, 360.0 / 2048))


def test_shortest_circular_distance_and_displacement_wrap() -> None:
    """Distances and displacements take the shorter way around the circle."""
    distance = circular_distance_deg([359.0, 1.0, 180.0], 0.0)
    assert distance.tolist() == pytest.approx([-1.0, 1.0, -180.0])
    assert circular_displacement_deg(350.0, 10.0) == 20.0
    assert circular_displacement_deg(10.0, 350.0) == -20.0


def test_ee_footprint_has_exact_unit_mean_and_local_peak() -> None:
    """The excitatory footprint has the mean 1 and its peak at the source."""
    spec = SCCompteWMNetworkSpec()
    targets = spec.preferred_angles_deg("excitatory")
    weights = spec.connectivity_footprint("ee", 0.0, targets)
    assert float(np.mean(weights)) == pytest.approx(1.0, abs=2e-15)
    assert weights[0] == pytest.approx(spec.ee_j_plus, rel=2e-12)
    assert np.all(weights > 0.0)
    assert weights[0] > weights[len(weights) // 2]


def test_only_selected_control_projection_is_structured() -> None:
    """The projection to inhibitory cells is uniform unless its structure is selected."""
    spec = SCCompteWMNetworkSpec()
    targets = spec.preferred_angles_deg("inhibitory")
    assert np.array_equal(spec.connectivity_footprint("ei", 0.0, targets), np.ones(512))
    tuned = replace(spec, structured_ei=True)
    weights = tuned.connectivity_footprint("ei", 0.0, targets)
    assert float(np.mean(weights)) == pytest.approx(1.0, abs=2e-15)
    assert weights[0] == pytest.approx(spec.ei_j_plus, rel=2e-12)
    assert np.array_equal(spec.connectivity_footprint("ie", 0.0, targets), np.ones(512))


def test_modulated_set_scales_nmda_and_gabaa_separately() -> None:
    """Modulation raises NMDA by 20 and GABAA conductances by 40 percent."""
    control = SCCompteWMNetworkSpec()
    modulated = replace(control, modulated=True)
    assert modulated.recurrent_conductance_ns("ee") == pytest.approx(0.381 * 1.2)
    assert modulated.recurrent_conductance_ns("ei") == pytest.approx(0.292 * 1.2)
    assert modulated.recurrent_conductance_ns("ie") == pytest.approx(1.336 * 1.4)
    assert modulated.recurrent_conductance_ns("ii") == pytest.approx(1.024 * 1.4)


def test_sc_cue_profile_is_periodic_compact_and_peak_bound() -> None:
    """The cue has its peak at the centre and is zero from 18 degrees on."""
    spec = SCCompteWMNetworkSpec()
    current = spec.cue_current_pa(359.0, [359.0, 0.0, 17.0, 18.0, 180.0])
    assert current[0] == pytest.approx(200.0)
    assert 0.0 < current[1] < 200.0
    assert current[2] == 0.0
    assert current[3] == 0.0
    assert current[4] == 0.0


def test_activity_summary_recovers_ring_angle_rates_and_width() -> None:
    """Spikes of the cell at 90 degrees give that angle, full coherence and exact rates."""
    spec = SCCompteWMNetworkSpec()
    exc = np.zeros(spec.n_excitatory, dtype=np.int64)
    inh = np.ones(spec.n_inhibitory, dtype=np.int64)
    exc[512] = 20  # 90 degrees
    stats = summarize_activity(spec, exc, inh, window_ms=500.0)
    assert stats.bump_angle_deg == pytest.approx(90.0)
    assert stats.resultant_length == pytest.approx(1.0)
    assert stats.circular_width_deg == pytest.approx(0.0)
    assert stats.excitatory_rate_hz == pytest.approx(20 / (2048 * 0.5))
    assert stats.inhibitory_rate_hz == pytest.approx(2.0)


def test_statistics_fail_closed_on_empty_or_wrong_shape() -> None:
    """A window without excitatory spikes and counts of another size are refused."""
    spec = SCCompteWMNetworkSpec()
    with pytest.raises(ValueError, match="at least one"):
        summarize_activity(spec, np.zeros(2048), np.zeros(512), 500.0)
    with pytest.raises(ValueError, match="match"):
        summarize_activity(spec, np.ones(8), np.ones(512), 500.0)


def test_protocol_rejects_non_physical_widths() -> None:
    """A cue is not wider than the circle, and its current is positive."""
    with pytest.raises(ValueError, match="must not exceed"):
        SCCompteProtocolSpec(cue_half_width_deg=181.0)
    with pytest.raises(ValueError, match="^cue_peak_pa must be finite and positive$"):
        SCCompteProtocolSpec(cue_peak_pa=0.0)


@pytest.mark.parametrize("seed", [1.5, 42.0, True, "42", -1, 1 << 64, np.float64(42.0)])
def test_a_seed_that_is_no_unsigned_integer_is_refused(seed: Any) -> None:
    """The seed addresses the event streams, so every runtime needs the same whole number."""
    with pytest.raises(ValueError, match="^seed must fit an unsigned 64-bit integer$"):
        SCCompteWMNetworkSpec(seed=seed)


@pytest.mark.parametrize("seed", [np.int64(43), np.uint64((1 << 64) - 1), np.uint8(7)])
def test_a_numpy_integer_seed_becomes_a_python_integer(seed: Any) -> None:
    """A seed from a NumPy array is the same number for every runtime."""
    spec = SCCompteWMNetworkSpec(seed=seed)
    assert type(spec.seed) is int
    assert spec == SCCompteWMNetworkSpec(seed=int(str(seed)))


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"identity": "other"}, "^identity is fixed to SC-COMPTE-WM-NETWORK$"),
        ({"dt_ms": 0.0}, "^dt_ms must be finite and positive$"),
        ({"magnesium_mm": math.inf}, "^magnesium_mm must be finite and positive$"),
        ({"dt_ms": 3.0}, "^dt_ms must not exceed the fastest enrolled synaptic time constant$"),
        ({"ee_j_plus": 1.0}, "^structured footprint peaks must exceed their unit mean$"),
        ({"ei_j_plus": 0.5}, "^structured footprint peaks must exceed their unit mean$"),
        ({"ee_sigma_deg": 181.0}, "^footprint sigma must not exceed 180 degrees$"),
        ({"ei_sigma_deg": 181.0}, "^footprint sigma must not exceed 180 degrees$"),
    ],
)
def test_a_specification_outside_its_bounds_is_refused(
    change: dict[str, Any], refusal: str
) -> None:
    """The identity, the times, the peaks and the widths are checked when the value is made."""
    with pytest.raises(ValueError, match=refusal):
        SCCompteWMNetworkSpec(**change)


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ({"capacitance_nf": 0.0}, "^capacitance_nf must be finite and positive$"),
        ({"leak_conductance_ns": math.nan}, "^leak_conductance_ns must be finite and positive$"),
        ({"refractory_ms": -1.0}, "^refractory_ms must be finite and positive$"),
        ({"leak_reversal_mv": math.nan}, "^cell potentials must be finite$"),
        ({"reset_mv": -50.0}, "^reset_mv must be below threshold_mv$"),
    ],
)
def test_a_cell_outside_its_bounds_is_refused(change: dict[str, float], refusal: str) -> None:
    """The membrane, the refractory time and the order of the potentials are checked."""
    with pytest.raises(ValueError, match=refusal):
        replace(SCCompteCellSpec(0.5, 25.0), **change)


def test_angles_that_are_no_finite_row_are_refused() -> None:
    """The circular functions take finite numbers and one row of angles."""
    with pytest.raises(ValueError, match="^center_deg must be finite$"):
        circular_distance_deg([0.0], math.nan)
    for angles in (np.zeros((1, 1)), np.asarray([math.inf])):
        with pytest.raises(ValueError, match="^angles_deg must be a finite one-dimensional array$"):
            circular_distance_deg(angles, 0.0)
    for before, after in ((math.nan, 0.0), (0.0, math.inf)):
        with pytest.raises(ValueError, match="^circular angles must be finite$"):
            circular_displacement_deg(before, after)


def test_an_unknown_population_is_refused() -> None:
    """Only the two rings of the network have preferred angles."""
    population: Any = "other"
    with pytest.raises(ValueError, match="^population must be 'excitatory' or 'inhibitory'$"):
        SCCompteWMNetworkSpec().preferred_angles_deg(population)


def test_a_footprint_that_no_ring_can_hold_is_refused() -> None:
    """Targets that are absent or all at one angle, and a peak too high for the unit mean."""
    spec = SCCompteWMNetworkSpec()
    for targets in ([], [math.nan]):
        with pytest.raises(ValueError, match="^target_angles_deg must be a non-empty finite "):
            spec.connectivity_footprint("ee", 0.0, targets)
    with pytest.raises(ValueError, match="requires non-degenerate target angles$"):
        spec.connectivity_footprint("ee", 0.0, [0.0])
    with pytest.raises(ValueError, match="produce non-positive distal weights$"):
        replace(spec, ee_j_plus=100.0).connectivity_footprint("ee", 0.0, [0.0, 90.0, 180.0, 270.0])


def test_spike_counts_that_are_no_counts_are_refused() -> None:
    """Statistics need finite counts that are not negative, and a window with a length."""
    spec = SCCompteWMNetworkSpec()
    exc, inh = np.ones(2048), np.ones(512)
    with pytest.raises(ValueError, match="^window_ms must be finite and positive$"):
        summarize_activity(spec, exc, inh, 0.0)
    for fault, refusal in ((math.nan, "must be finite$"), (-1.0, "must be non-negative$")):
        for population in (exc, inh):
            sound = float(population[-1])
            population[-1] = fault
            with pytest.raises(ValueError, match=refusal):
                summarize_activity(spec, exc, inh, 500.0)
            population[-1] = sound


@pytest.mark.parametrize("name", ["structured_ei", "allow_recurrent_autapses", "modulated"])
@pytest.mark.parametrize("value", [2, 1, 0, 1.0, "yes", None])
def test_a_mode_that_is_no_truth_value_is_refused(name: str, value: Any) -> None:
    """The runtimes read other values in different ways, so a mode is on or off."""
    mode: dict[str, Any] = {name: value}
    with pytest.raises(ValueError, match=f"^{name} must be True or False$"):
        SCCompteWMNetworkSpec(**mode)


@pytest.mark.parametrize("name", ["structured_ei", "allow_recurrent_autapses", "modulated"])
def test_a_numpy_truth_value_becomes_a_python_one(name: str) -> None:
    """A mode from a NumPy array is the same mode for every runtime."""
    mode: dict[str, Any] = {name: np.bool_(True)}
    assert getattr(SCCompteWMNetworkSpec(**mode), name) is True
