# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio complete-state and raw-result custody (public Python surface)

"""Complete state and raw-result custody of Studio runs.

Every case fails on the former behaviour, which chose state variables by name
heuristics (recording AdEx parameters ``a``/``b`` as state and dropping the
adaptive threshold ``theta``), labelled the post-step sample ``t`` with
``t*dt``, returned the decimated plot samples as the result and kept no
initial or final snapshot.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from sc_neurocore.neurons.models.adaptive_threshold_if import AdaptiveThresholdIFNeuron
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.neurons.models.amari_field import AmariNeuralField
from sc_neurocore.neurons.models.dendrify import DendrifyNeuron
from sc_neurocore.neurons.models.hodgkin_huxley import HodgkinHuxleyNeuron
from sc_neurocore.studio.model_run_contract import ModelSimulationFailure
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.simulation import MAX_PLOT_POINTS, simulate
from sc_neurocore.studio.state_layout import (
    StateLayout,
    StateObservationError,
    declared_state,
    equation_state,
    observe_layout,
    read_variable,
    snapshot,
)

ATIF = "AdaptiveThresholdIFNeuron"
ATIF_OVERRIDES = {"delta_theta": 8.0, "tau_theta": 30.0, "theta_rest": -48.0}

REPRESENTATIVES: dict[str, tuple[str, ...]] = {
    # adaptive threshold, multi-state conductance, map, population rate,
    # stochastic, multi-compartment
    ATIF: ("v", "theta"),
    "HodgkinHuxleyNeuron": ("v", "m", "h", "n"),
    "RulkovMapNeuron": ("x", "y"),
    "JansenRitUnit": ("y0", "y3", "y1", "y4", "y2", "y5"),
    "PoissonNeuron": ("rng_state",),
    "DendrifyNeuron": ("v_s", "v_d", "d_timer"),
}


def _run(name: str, **kwargs: Any) -> dict[str, Any]:
    return simulate_model(name, use_fast_path=False, **kwargs)


class TestDeclaredLayout:
    """Compare descriptor declarations with observations from live catalogue models."""

    @pytest.mark.parametrize(("name", "expected"), sorted(REPRESENTATIVES.items()))
    def test_layout_follows_the_descriptor_not_name_heuristics(
        self, name: str, expected: tuple[str, ...]
    ) -> None:
        """Preserve descriptor order, shape and roles in both raw and displayed data."""
        source, _stem, declared = declared_state(name)
        assert source == "descriptor"
        assert tuple(spec.name for spec in declared) == expected
        result = _run(name, duration=2.0)
        layout = result["state_layout"]
        assert [v["name"] for v in layout["variables"]] == list(expected)
        assert layout["recorded"] == list(expected)
        assert set(result["states"]) == set(expected)
        assert set(result["raw"]["states"]) == set(expected)
        assert all(v["kind"] == "scalar" and v["shape"] == [] for v in layout["variables"])
        assert all(
            v["role"] in {"biological", "auxiliary", "unassigned"} for v in layout["variables"]
        )
        assert layout["complete"] is True, layout["incomplete_reasons"]

    def test_parameters_are_not_recorded_as_state(self) -> None:
        """Keep fixed AdEx coefficients out of the membrane and adaptation traces."""
        result = _run("AdExNeuron", duration=2.0)
        assert list(result["states"]) == ["v", "w"]
        assert "a" not in result["states"] and "b" not in result["states"]

    def test_profile_roles_and_units_are_carried(self) -> None:
        """Compare the declared Lapicque profile with the actual start of the run."""
        result = _run("LapicqueNeuron", duration=2.0)
        layout = result["state_layout"]
        assert layout["source"] == "descriptor"
        assert layout["schema_profile"] == "lapicque"
        by_name = {v["name"]: v for v in layout["variables"]}
        assert by_name["v"]["role"] == "biological"
        assert by_name["v"]["unit"] == "normalised polarisation"
        assert by_name["v"]["declared_init"] == result["initial_state"]["v"] == 0.0

    def test_vector_state_keeps_its_shape(self) -> None:
        """Preserve the complete neural field in raw samples and both snapshots."""
        result = _run("AmariNeuralField", duration=2.0)
        by_name = {v["name"]: v for v in result["state_layout"]["variables"]}
        assert by_name["u"]["kind"] == "vector"
        assert by_name["u"]["shape"] == [64]
        assert by_name["u"]["trace"] == "per-step"
        assert "u" not in result["states"]
        assert np.asarray(result["raw"]["vector_states"]["u"]).shape == (result["n_steps"], 64)
        assert len(result["initial_state"]["u"]) == 64
        assert len(result["final_state"]["u"]) == 64
        assert result["state_layout"]["complete"] is True

    def test_undeclared_layout_is_reported_not_guessed(self) -> None:
        """Expose incomplete state after two full calcium updates."""
        # AstrocyteNeuron mirrors the wrapped astrocyte's calcium into ``v``, so
        # it declares no state of its own while ``v`` moves. RallCableNeuron
        # stood here until its compartment vector became declarable.
        result = _run("AstrocyteNeuron", duration=20.0)
        assert result["dt"] == 10.0
        assert result["n_steps"] == 2
        layout = result["state_layout"]
        assert layout["source"] == "undeclared"
        assert layout["variables"] == []
        assert layout["complete"] is False
        assert "v" in layout["undeclared_mutable"]
        assert result["states"] == {}
        assert result["initial_state"] == {} and result["final_state"] == {}

    def test_private_registers_outside_the_declared_layout_make_custody_incomplete(
        self,
    ) -> None:
        """Report changes to private SRM registers outside the declared state."""
        result = _run("SRM0Neuron", duration=5.0)
        layout = result["state_layout"]
        assert layout["complete"] is False
        assert any(name.startswith("_") for name in layout["undeclared_mutable"])
        assert any("not declared state" in reason for reason in layout["incomplete_reasons"])

    def test_poisson_register_is_carried_by_the_live_instance(self) -> None:
        """Compare the declared generator register with its observed initial and final values."""
        result = _run("PoissonNeuron", duration=2.0)
        assert result["state_layout"]["complete"] is True
        assert result["initial_state"]["rng_state"] != result["final_state"]["rng_state"]
        assert result["raw"]["states"]["rng_state"][-1] == result["final_state"]["rng_state"]


class TestObservationClockAndSnapshots:
    """Check each post-step observation against independently advanced model instances."""

    def test_samples_are_post_step_and_snapshots_are_exact(self) -> None:
        """Match the adaptive threshold trace, reset events and both endpoint states."""
        result = _run(ATIF, param_overrides=ATIF_OVERRIDES, current=20.0, duration=50.0)
        dt = result["dt"]
        n = result["n_steps"]
        assert result["observation"] == {
            "clock": "post-step",
            "dt": dt,
            "initial_time_ms": 0.0,
            "sample_time_ms": "(index + 1) * dt",
            "drive_interval_ms": "[index * dt, (index + 1) * dt)",
        }
        assert result["time"] == [(i + 1) * dt for i in range(n)]

        reference = AdaptiveThresholdIFNeuron(**ATIF_OVERRIDES)
        assert result["initial_state"] == {"v": reference.v, "theta": reference.theta}
        expected_v: list[float] = []
        expected_theta: list[float] = []
        spikes: list[int] = []
        for t in range(n):
            if reference.step(20.0):
                spikes.append(t)
            expected_v.append(reference.v)
            expected_theta.append(reference.theta)
        assert result["raw"]["states"] == {"v": expected_v, "theta": expected_theta}
        assert result["final_state"] == {"v": reference.v, "theta": reference.theta}
        assert result["spikes"] == spikes
        assert result["raw"]["spike_indices"] == spikes
        assert result["raw"]["spike_times_ms"] == [(t + 1) * dt for t in spikes]

    def test_multi_state_final_snapshot_matches_the_instance(self) -> None:
        """Compare every final Hodgkin-Huxley gate and voltage with direct integration."""
        result = _run("HodgkinHuxleyNeuron", duration=5.0)
        reference = HodgkinHuxleyNeuron()
        for sample in result["raw"]["drive"]:
            reference.step(sample)
        assert result["final_state"] == {
            name: getattr(reference, name) for name in ("v", "m", "h", "n")
        }

    def test_equation_playground_shares_the_contract(self) -> None:
        """Verify the equation playground uses the same observation clock and snapshots."""
        result = simulate(["dv/dt = I"], init={"v": 0.5}, dt=0.1, duration=1.0, current=1.0)
        assert result["state_layout"]["source"] == "equations"
        assert result["state_layout"]["recorded"] == ["v"]
        assert result["initial_state"] == {"v": 0.5}
        assert result["time"][0] == pytest.approx(0.1)
        assert result["raw"]["states"]["v"][0] == pytest.approx(0.6)
        assert result["final_state"]["v"] == pytest.approx(1.5)
        assert result["state_layout"]["complete"] is True

    def test_equation_playground_non_finite_state_is_a_failure_not_a_nan_trace(
        self,
    ) -> None:
        """Report the first non-finite equation value at the failing step."""
        with pytest.raises(ModelSimulationFailure) as info:
            simulate(["dv/dt = v*v"], init={"v": 1e200}, dt=1.0, duration=3.0, current=0.0)
        assert info.value.model == "ode"
        assert info.value.step == 0
        assert info.value.backend == "python"
        assert info.value.time_ms == 0.0
        assert info.value.diagnostic == "equation step could not produce a finite result"


class TestDisplayProjection:
    """Check display decimation at the plot boundary and across longer recordings."""

    @pytest.mark.parametrize("n_steps", [MAX_PLOT_POINTS + 1, 9_999])
    def test_boundaries_keep_the_bound_the_final_sample_and_every_spike_peak(
        self, n_steps: int
    ) -> None:
        """Retain spike peaks, endpoints and the plot size bound under decimation."""
        result = _run(ATIF, current=20.0, duration=n_steps * 0.1)
        assert result["n_steps"] == n_steps
        display = result["display"]
        assert display["method"] == "bucket-extrema"
        assert display["point_count"] <= MAX_PLOT_POINTS
        assert len(result["time"]) == len(result["states"]["v"]) == display["point_count"]
        index = display["sample_index"]
        assert index[0] == 0 and index[-1] == n_steps - 1
        raw_v = np.asarray(result["raw"]["states"]["v"])
        assert result["states"]["v"] == raw_v[index].tolist()
        assert max(result["states"]["v"]) == raw_v.max()
        assert min(result["states"]["v"]) == raw_v.min()
        assert result["states"]["v"][-1] == result["final_state"]["v"]
        assert len(result["spikes"]) == result["spike_count"] > 0
        assert result["spikes"] == result["raw"]["spike_indices"]
        assert result["effective_inputs"]["display_points"] == display["point_count"]

    def test_short_run_is_shown_in_full(self) -> None:
        """Keep every observation when the run fits in the display budget."""
        result = _run(ATIF, duration=10.0)
        assert result["display"]["method"] == "identity"
        assert result["display"]["sample_index"] == list(range(result["n_steps"]))
        assert result["states"] == result["raw"]["states"]

    def test_equation_playground_boundaries(self) -> None:
        """Preserve the terminal sample of a long equation run in its plot."""
        for n_steps in (MAX_PLOT_POINTS + 1, 9_999):
            result = simulate(
                ["dv/dt = I"], init={"v": 0.0}, dt=0.1, duration=n_steps * 0.1, current=1.0
            )
            assert result["n_steps"] == n_steps
            assert len(result["time"]) <= MAX_PLOT_POINTS
            assert result["display"]["sample_index"][-1] == n_steps - 1
            assert len(result["raw"]["states"]["v"]) == n_steps


class TestRawExportAndReplay:
    """Check full resolution output and its replay independently of the display."""

    def test_raw_arrays_survive_json_and_replay_independently(self) -> None:
        """Reconstruct a driven adaptive neuron from serialized inputs and compare each state."""
        result = _run(ATIF, param_overrides=ATIF_OVERRIDES, protocol="sine", duration=50.0)
        exported = json.loads(json.dumps(result, allow_nan=False))
        receipt = exported["effective_inputs"]
        raw = exported["raw"]
        assert raw["included"] is True
        assert len(raw["drive"]) == exported["n_steps"]

        # Independent replay: rebuild the model from the receipt, drive it with
        # the exported raw drive, compare every raw sample and both snapshots.
        assert receipt["model"] == ATIF
        replay = AdaptiveThresholdIFNeuron(**receipt["parameters"])
        assert exported["initial_state"] == {"v": replay.v, "theta": replay.theta}
        replayed: dict[str, list[float]] = {"v": [], "theta": []}
        spikes: list[int] = []
        for t, sample in enumerate(raw["drive"]):
            if replay.step(sample):
                spikes.append(t)
            replayed["v"].append(replay.v)
            replayed["theta"].append(replay.theta)
        assert replayed == raw["states"]
        assert spikes == raw["spike_indices"]
        assert exported["final_state"] == {"v": replay.v, "theta": replay.theta}

    def test_raw_block_declares_its_budget(self) -> None:
        """Account for every raw sample against the advertised element budget."""
        result = _run(ATIF, duration=1.0)
        raw = result["raw"]
        assert raw["schema_version"] == "studio.raw-trace.v1"
        assert raw["element_budget"] == 2_000_000
        assert raw["element_count"] == result["n_steps"] * 3
        assert raw["vector_snapshots_only"] == []


class TestRustBackendCustody:
    """Check the limits of native batch state reporting against actual Rust output."""

    def test_rust_result_is_never_presented_as_complete_state(self) -> None:
        """Compare the native AdEx trace and spike bins with the Studio receipt."""
        from sc_neurocore_engine.studio import get_batch_simulate

        result = simulate_model("AdExNeuron", current=500.0, duration=50.0)
        assert result["effective_inputs"]["backend"] == "rust"
        drive = np.full(500, 500.0)
        assert result["raw"]["drive"] == drive.tolist()
        packet = get_batch_simulate()("AdExNeuron", 500, drive)
        expected = np.asarray(packet["voltages"])
        assert expected.shape == (500,)
        assert np.ptp(expected) > 0
        assert len(packet["spikes"]) > 0
        np.testing.assert_array_equal(result["raw"]["spike_indices"], packet["spikes"])
        assert result["raw"]["states"] == {"v": expected.tolist()}
        assert result["final_state"] == {"v": expected[-1]}
        assert result["initial_state"] is None
        layout = result["state_layout"]
        assert layout["complete"] is False
        by_name = {v["name"]: v for v in layout["variables"]}
        assert by_name["w"]["observable"] is False
        assert by_name["w"]["reason"] == "not exported by the Rust batch backend"
        assert "the Rust batch backend exposes no initial snapshot" in layout["custody_notes"]
        assert result["time"][0] == pytest.approx(0.1)


class TestLayoutPrimitives:
    """Validate observable state types and enforce completeness and trace budgets."""

    def test_observe_layout_reports_each_kind(self) -> None:
        """Classify real scalar and flag fields and diagnose a damaged state mapping."""
        neuron = DendrifyNeuron()
        state = vars(neuron).copy()
        declared = equation_state(["v_s", "d_active", "v_d", "d_timer"], None)
        state["v_d"] = "unavailable"
        del state["d_timer"]
        layout = observe_layout(state, "equations", "", declared, n_steps=10, element_budget=100)
        by_name = {v.name: v for v in layout.variables}
        soma = by_name["v_s"]
        assert (soma.kind, soma.shape, soma.trace) == ("scalar", (), "per-step")
        flag = by_name["d_active"]
        assert (flag.kind, flag.shape, flag.observable) == ("scalar", (), True)
        assert read_variable(state, flag) == float(neuron.d_active)
        assert by_name["v_d"].observable is False
        assert by_name["d_timer"].reason == "not an attribute of the model instance"
        assert layout.complete is False

    def test_field_recording_transitions_at_the_element_budget(self) -> None:
        """Record all ten field updates only when the budget covers every component."""
        field = AmariNeuralField(n=64)
        declaration = declared_state("AmariNeuralField")
        full = observe_layout(field, *declaration, n_steps=10, element_budget=640)
        (vector,) = full.variables
        assert (vector.name, vector.kind, vector.shape, vector.trace) == (
            "u",
            "vector",
            (64,),
            "per-step",
        )
        tight = observe_layout(field, *declaration, n_steps=10, element_budget=639)
        assert tight.variables[0].trace == "snapshots-only"
        assert "u: recorded in snapshots only" in tight.incomplete_reasons()

    def test_read_variable_enforces_kind_shape_and_finiteness(self) -> None:
        """Refuse corrupted scalar and field snapshots against their original layouts."""
        neuron = AdaptiveThresholdIFNeuron()
        layout = observe_layout(neuron, *declared_state(ATIF), n_steps=1, element_budget=10)
        scalar = next(v for v in layout.variables if v.name == "v")
        state = snapshot(neuron, layout)
        assert state["v"] == neuron.v
        with pytest.raises(StateObservationError, match="non-finite"):
            read_variable({**state, "v": float("nan")}, scalar)
        with pytest.raises(StateObservationError, match="no longer a scalar"):
            read_variable({**state, "v": np.zeros(2)}, scalar)

        field = AmariNeuralField(n=128)
        layout = observe_layout(
            field, *declared_state("AmariNeuralField"), n_steps=1, element_budget=128
        )
        (vector,) = layout.variables
        with pytest.raises(StateObservationError, match="changed shape"):
            read_variable(AmariNeuralField(n=64), vector)
        assert field.u is not None
        field.u[-1] = np.inf
        with pytest.raises(StateObservationError, match="non-finite"):
            read_variable(field, vector)

    def test_equation_state_and_public_layout(self) -> None:
        """Respect explicit initial values and publish an empty equation layout consistently."""
        declared = equation_state(["v", "w"], {"v": 1.0})
        assert [(d.name, d.declared_init) for d in declared] == [("v", 1.0), ("w", None)]
        layout = StateLayout(source="equations", schema_profile="", variables=())
        public = layout.to_public_dict()
        assert public["schema_version"] == "studio.state-layout.v1"
        assert public["complete"] is True and public["variables"] == []

    def test_descriptor_state_is_declared_for_every_registered_class(self) -> None:
        """Identify each catalogue model still lacking a state declaration."""
        undeclared = sorted(
            name for name in MODEL_MODULES if declared_state(name)[0] == "undeclared"
        )
        # These models still lack declared state. Keep this list exact so a new gap
        # or an improved declaration requires a review of the observation contract.
        assert undeclared == [
            "AstrocyteNeuron",
            "GLMNeuron",
            "GammaRenewalNeuron",
            "HybridFisherPosnerLIFNeuron",
            "InhomogeneousPoissonNeuron",
        ]
        assert declared_state(ATIF)[0] == "descriptor"
