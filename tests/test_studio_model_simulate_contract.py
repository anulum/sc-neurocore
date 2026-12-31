# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio model-run contract (public Python surface)

"""Fail-closed contract of ``simulate_model`` and the model-run input resolver.

Every case here fails on the former behaviour, which filtered unknown overrides,
rounded integer fields, retried constructors with defaults, retried ``step``
with casts, replaced numerical failures by ``spike = 0`` and non-scalar or
non-finite state by ``0.0``.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from sc_neurocore.neurons.models.adaptive_threshold_if import AdaptiveThresholdIFNeuron
from sc_neurocore.studio.model_run_contract import (
    RECEIPT_SCHEMA_VERSION,
    STUDIO_DEFAULT_DT_MS,
    ModelInputError,
    ModelSimulationFailure,
    bounded_diagnostic,
    model_drive_contract,
    model_parameter_contracts,
    resolve_model_run_inputs,
)
from sc_neurocore.studio.models import simulate_model
from sc_neurocore.studio.simulation import MAX_STEPS
from sc_neurocore.studio.trace_projection import RAW_ELEMENT_BUDGET
from tests.engine_requirement import require_engine
from tests.studio_linked_installation import run_in_installation
from tests.studio_model_descriptor_installation import installation_with_descriptors

ATIF = "AdaptiveThresholdIFNeuron"
ATIF_OVERRIDES = {"delta_theta": 8.0, "tau_theta": 30.0, "theta_rest": -48.0}


def _rejects(**kwargs: object) -> ModelInputError:
    with pytest.raises(ModelInputError) as info:
        simulate_model(**kwargs)  # type: ignore[arg-type]  # invalid inputs are the subject
    return info.value


# The modules that decide a missing descriptor's state layout, laid out as real
# copies so that a child's coverage of them counts.
_LAYOUT_MODULES = ("studio/model_simulate.py", "studio/state_layout.py")
_UNDECLARED_RUN = """
import json
import sys

from sc_neurocore.neurons import model_catalogue
from sc_neurocore.studio.models import simulate_model

result = simulate_model(sys.argv[1], duration=1.0, use_fast_path=False)
print(
    json.dumps(
        {
            "catalogue": model_catalogue.__file__,
            "states": result["states"],
            "state_layout": result["state_layout"],
            "state_recording": result["effective_inputs"]["state_recording"],
        }
    )
)
"""


class TestParameterContracts:
    """Derive constructor fields and current input types from actual catalogue classes."""

    def test_monitor_bin_survives_a_type_checking_only_population_annotation(self) -> None:
        """Resolve a numeric default and measure two complete bins on a real population."""
        from sc_neurocore.network import Network, Population, RateMonitor
        from sc_neurocore.neurons.equation_builder import EquationNeuron

        contracts = model_parameter_contracts(RateMonitor)
        assert set(contracts.overridable) == {"bin_ms"}
        assert "population" in contracts.unsupported
        width = contracts.overridable["bin_ms"]
        assert width.kind == "int" and isinstance(width.default, int)
        population = Population(
            EquationNeuron,
            2,
            params={
                "equations": {"v": "v + 1"},
                "dt": 1.0,
                "method": "map",
                "state": {"v": 0.0},
                "threshold": "v >= 2.0",
                "reset": {"v": "0.0"},
            },
        )
        monitor = RateMonitor(population, bin_ms=width.default)
        Network(population, monitor).run(0.020, dt=0.001, backend="python")
        np.testing.assert_allclose(monitor.rate, [500.0, 500.0])

    def test_adaptive_threshold_if_exposes_every_float_field(self) -> None:
        """Expose every AdaptiveThresholdIF field with its declared floating-point default."""
        contracts = model_parameter_contracts(AdaptiveThresholdIFNeuron)
        names = {field.name for field in dataclasses.fields(AdaptiveThresholdIFNeuron)}
        assert set(contracts.overridable) == names
        assert contracts.unsupported == {}
        assert all(contract.kind == "float" for contract in contracts.overridable.values())
        assert contracts.overridable["tau_theta"].default == 50.0

    def test_non_numeric_private_and_derived_fields_are_named_unsupported(self) -> None:
        """Name unsupported integrators, inherited state, private buffers and derived fields."""
        from sc_neurocore.studio.model_introspection import _load_class

        adex = model_parameter_contracts(_load_class("AdExNeuron"))
        assert "integrator" not in adex.overridable
        assert adex.unsupported["integrator"].startswith("non-numeric field")

        rall = model_parameter_contracts(_load_class("RallCableNeuron"))
        assert "v" not in rall.overridable
        assert "init=False" in rall.unsupported["v"]

        arcane = model_parameter_contracts(_load_class("ArcaneNeuron"))
        assert "_hist_idx" not in arcane.overridable
        assert arcane.unsupported["_hist_idx"] == "private model state is not an input"

        integer_qif = model_parameter_contracts(_load_class("IntegerQIFNeuron"))
        assert integer_qif.overridable["v_threshold"].kind == "int"

    def test_drive_contract_follows_the_step_signature(self) -> None:
        """Distinguish integer drive ports and refuse an unsupplied glutamate argument."""
        from sc_neurocore.studio.model_introspection import _load_class

        integer_qif = model_drive_contract("IntegerQIFNeuron", _load_class("IntegerQIFNeuron"))
        assert (integer_qif.parameter, integer_qif.kind) == ("current", "int")
        loihi = model_drive_contract("Loihi2Neuron", _load_class("Loihi2Neuron"))
        assert (loihi.parameter, loihi.kind) == ("weighted_input", "int")
        formal = model_drive_contract("McCullochPittsNeuron", _load_class("McCullochPittsNeuron"))
        assert (formal.parameter, formal.kind) == ("excitatory_count", "int")
        atif = model_drive_contract(ATIF, AdaptiveThresholdIFNeuron)
        assert (atif.parameter, atif.kind, atif.positional_only) == ("current", "float", False)
        with pytest.raises(ModelInputError) as info:
            model_drive_contract("DendriticNMDANeuron", _load_class("DendriticNMDANeuron"))
        assert info.value.field == "step"
        assert "glutamate" in info.value.reason

    def test_plain_class_contracts_keep_only_declared_numeric_inputs(self) -> None:
        """Expose numeric knobs while keeping schema objects and variadic keywords out."""
        from sc_neurocore._native.learning_wgpu import RustWgpuRuleLayer
        from sc_neurocore.neurons.universal_dsl import UniversalNeuron

        rule_layer = model_parameter_contracts(RustWgpuRuleLayer)
        assert rule_layer.overridable["count"].kind == "int"
        assert rule_layer.overridable["weight"].default == 0.5
        assert "kwargs" not in rule_layer.overridable and "kwargs" not in rule_layer.unsupported

        schema_neuron = model_parameter_contracts(UniversalNeuron)
        assert schema_neuron.overridable["dt_override"].kind == "float"
        assert schema_neuron.overridable["random_stream"].default == 0
        assert schema_neuron.unsupported["schema"].startswith("non-numeric field")
        assert schema_neuron.unsupported["parameter_overrides"].startswith("non-numeric field")
        assert schema_neuron.unsupported["method_override"] == "non-numeric field (str | None)"

    def test_drive_contract_distinguishes_other_real_stochastic_components(self) -> None:
        """Reject components whose real ports cannot accept a named scalar drive."""
        from sc_neurocore.layers.sc_dense_layer import SCDenseLayer
        from sc_neurocore.neurons.universal_dsl import UniversalNeuron
        from sc_neurocore.sources.bitstream_current_source import BitstreamCurrentSource

        for component, reason in (
            (SCDenseLayer, "model has no step() method"),
            (BitstreamCurrentSource, "step() takes no drive input"),
            (UniversalNeuron, "step() takes no drive input"),
        ):
            with pytest.raises(ModelInputError) as info:
                model_drive_contract(component.__name__, component)
            assert info.value.to_public_detail() == {
                "error": "invalid_model_input",
                "model": component.__name__,
                "field": "step",
                "reason": reason,
            }

    def test_local_diagnostic_limits_a_real_trace_shape_error(self) -> None:
        """Keep a short NumPy diagnostic and bound a long multidimensional one."""
        with pytest.raises(ValueError) as short:
            np.zeros(3).reshape(2, 2)
        assert bounded_diagnostic(short.value) == f"ValueError: {short.value}"

        with pytest.raises(ValueError) as long:
            np.broadcast_arrays(np.zeros((2,) + (1,) * 24), np.zeros((3,) + (1,) * 24))
        log_text = f"ValueError: {long.value}"
        assert len(log_text) > 200
        assert bounded_diagnostic(long.value) == f"{log_text[:197]}..."


class TestRejectedRequests:
    """Refuse invalid runs before construction or stepping can substitute another experiment."""

    def test_unknown_model_name(self) -> None:
        """Return a structured name refusal for an identity outside the catalogue."""
        error = _rejects(name="NoSuchNeuron")
        assert (error.model, error.field, error.reason) == ("NoSuchNeuron", "name", "unknown model")
        assert error.to_public_detail() == {
            "error": "invalid_model_input",
            "model": "NoSuchNeuron",
            "field": "name",
            "reason": "unknown model",
        }

    @pytest.mark.parametrize("max_steps", [0, -1, True, 1.5])
    def test_invalid_step_cap_is_refused_before_model_execution(self, max_steps: object) -> None:
        """Preserve the cap diagnostic through the public named model simulator."""
        with pytest.raises(ModelInputError) as info:
            simulate_model(ATIF, dt=0.1, duration=0.4, current=2.0, max_steps=cast(int, max_steps))
        assert info.value.to_public_detail() == {
            "error": "invalid_model_input",
            "model": ATIF,
            "field": "max_steps",
            "reason": "must be a positive integer",
        }

    def test_unknown_parameter_is_rejected_not_filtered(self) -> None:
        """Report the unknown constructor keyword instead of silently dropping it."""
        error = _rejects(name=ATIF, param_overrides={"no_such_parameter": 1.0})
        assert (error.model, error.field, error.reason) == (
            ATIF,
            "params.no_such_parameter",
            "unknown parameter",
        )

    def test_non_numeric_field_is_rejected_not_defaulted(self) -> None:
        """Refuse a numeric integrator override using the constructor's declared type."""
        error = _rejects(name="AdExNeuron", param_overrides={"integrator": 1.0})
        assert error.field == "params.integrator"
        assert error.reason.startswith("not overridable: non-numeric field")

    def test_fractional_value_for_integer_field(self) -> None:
        """Refuse a fractional threshold before an integer model is constructed."""
        error = _rejects(name="IntegerQIFNeuron", param_overrides={"v_threshold": 30.5})
        assert error.field == "params.v_threshold"
        assert "fractional" in error.reason

    @pytest.mark.parametrize("model,field", [(ATIF, "tau_m"), ("PoissonNeuron", "seed")])
    @pytest.mark.parametrize(
        "value", [float("nan"), float("inf"), -float("inf"), True, False, "10"]
    )
    def test_non_finite_or_non_numeric_value(self, value: object, model: str, field: str) -> None:
        """Reject booleans and non-finite/non-numeric values for float and integer fields."""
        error = _rejects(name=model, param_overrides={field: value})
        assert (error.field, error.reason) == (f"params.{field}", "must be a finite number")

    def test_dt_inside_params_is_rejected(self) -> None:
        """Require the run timestep field rather than a second dt constructor override."""
        error = _rejects(name=ATIF, param_overrides={"dt": 0.05})
        assert error.field == "params.dt"

    @pytest.mark.parametrize("value", [10**400, -(10**400)])
    def test_integer_outside_float64_is_refused_for_a_float_field(self, value: int) -> None:
        """Refuse exact integers a floating-point constructor cannot represent as finite."""
        error = _rejects(name=ATIF, param_overrides={"tau_m": value})
        assert (error.field, error.reason) == ("params.tau_m", "must be a finite number")

    def test_invalid_constructor_is_reported_not_replaced_by_defaults(self) -> None:
        """Keep the rejected field and local cause, never substitute a default model."""
        error = _rejects(name=ATIF, param_overrides={"theta_rest": -70.0}, use_fast_path=False)
        assert (error.model, error.field) == (ATIF, "constructor")
        assert error.reason == "model constructor rejected the supplied parameters"
        assert isinstance(error.__cause__, ValueError)
        assert "theta_rest must be greater than v_rest" in str(error.__cause__)

    def test_explicit_dt_on_a_model_without_timestep(self) -> None:
        """Refuse an undeclared clock while admitting the documented Studio default."""
        error = _rejects(name="ChialvoMapNeuron", dt=0.5, use_fast_path=False)
        assert error.field == "dt"
        assert "no integration timestep" in error.reason
        accepted = simulate_model("ChialvoMapNeuron", dt=STUDIO_DEFAULT_DT_MS, use_fast_path=False)
        assert accepted["effective_inputs"]["dt_source"] == "studio_default"
        assert accepted["dt"] == STUDIO_DEFAULT_DT_MS

    def test_fixed_step_model_reports_its_own_step_and_rejects_other_dt(self) -> None:
        """Keep the integer model's fixed one-millisecond clock in explicit and default runs."""
        error = _rejects(name="IntegerQIFNeuron", dt=0.1, use_fast_path=False)
        assert error.field == "dt"
        assert "fixed step of 1.0 ms" in error.reason
        accepted = simulate_model("IntegerQIFNeuron", duration=10.0, use_fast_path=False)
        assert accepted["dt"] == 1.0
        assert accepted["n_steps"] == 10
        assert accepted["effective_inputs"]["dt_source"] == "model_attribute"
        explicit = simulate_model("IntegerQIFNeuron", dt=1.0, duration=10.0, use_fast_path=False)
        assert explicit["states"] == accepted["states"]

    def test_unsupported_protocol_is_rejected_not_constant(self) -> None:
        """Name the unknown waveform instead of executing a constant-drive substitute."""
        error = _rejects(name=ATIF, protocol="sawtooth", use_fast_path=False)
        assert error.field == "protocol"
        assert "sawtooth" in error.reason

    def test_catalogue_bias_requires_a_sine_protocol(self) -> None:
        """Refuse a constant-drive bias before constructing the selected real model."""
        error = _rejects(name=ATIF, protocol="constant", bias=2.0)
        assert (error.model, error.field) == (ATIF, "bias")
        assert error.reason == "a bias applies to the sine protocol only, not 'constant'"

    def test_integer_drive_model_rejects_fractional_samples(self) -> None:
        """Refuse a sine waveform whose samples violate the integer drive contract."""
        error = _rejects(
            name="IntegerQIFNeuron", protocol="sine", current=10.0, use_fast_path=False
        )
        assert error.field == "current"
        assert "integral current samples" in error.reason

    @pytest.mark.parametrize("model", ["IntegerQIFNeuron", "McCullochPittsNeuron"])
    def test_a_fractional_constant_drive_is_a_wrong_input(self, model: str) -> None:
        """A model that counts takes 2.0 and names 1.5 as the drive that it cannot take."""
        error = _rejects(name=model, current=1.5, duration=5.0, use_fast_path=False)
        assert (error.model, error.field) == (model, "current")
        assert "integral current samples" in error.reason
        accepted = simulate_model(model, current=2.0, duration=5.0, use_fast_path=False)
        assert set(accepted["current_trace"]) == {2.0}

    @pytest.mark.parametrize(
        ("field", "drive"),
        [
            ("current", {"current": np.int64(2**53 + 1)}),
            ("bias", {"current": 0.0, "bias": 2**53 + 1, "protocol": "sine"}),
        ],
        ids=["numpy-current", "sine-bias"],
    )
    def test_integer_drive_refuses_unrepresentable_input_before_a_step(
        self, field: str, drive: dict[str, object]
    ) -> None:
        """Report an exact integer that the sampled drive cannot carry."""
        refusal = _rejects(name="IntegerQIFNeuron", duration=1.0, use_fast_path=False, **drive)
        assert (refusal.model, refusal.field) == ("IntegerQIFNeuron", field)
        assert refusal.reason == "integer drive value cannot be represented exactly in float64"

    def test_step_requiring_extra_inputs_is_rejected_before_running(self) -> None:
        """Name the missing glutamate input before a dendritic step can execute."""
        error = _rejects(name="DendriticNMDANeuron", use_fast_path=False)
        assert error.field == "step"
        assert "glutamate" in error.reason

    @pytest.mark.parametrize("field", ["duration", "frequency_hz"])
    def test_missing_positive_input_names_the_required_value(self, field: str) -> None:
        """Tell callers which missing run input to supply before starting a model."""
        error = _rejects(name=ATIF, **{field: None})
        assert error.to_public_detail() == {
            "error": "invalid_model_input",
            "model": ATIF,
            "field": field,
            "reason": f"missing {field}, pass {field} explicitly",
        }

    def test_duration_shorter_than_one_step(self) -> None:
        """Reject a run whose duration contains no complete model step."""
        error = _rejects(name=ATIF, duration=0.01, use_fast_path=False)
        assert error.field == "duration"

    def test_rejection_leaves_class_defaults_and_later_runs_untouched(self) -> None:
        """Keep class defaults and subsequent valid traces intact after rejected inputs."""
        before = simulate_model(ATIF, param_overrides=ATIF_OVERRIDES, use_fast_path=False)
        defaults = {f.name: f.default for f in dataclasses.fields(AdaptiveThresholdIFNeuron)}
        _rejects(name=ATIF, param_overrides={"tau_m": float("nan")})
        _rejects(name=ATIF, param_overrides={"theta_rest": -70.0}, use_fast_path=False)
        assert {
            f.name: f.default for f in dataclasses.fields(AdaptiveThresholdIFNeuron)
        } == defaults
        after = simulate_model(ATIF, param_overrides=ATIF_OVERRIDES, use_fast_path=False)
        assert after == before


class TestNumericalFailure:
    """Preserve step-local numerical faults instead of replacing invalid samples with zero."""

    def test_final_snapshot_rejects_nonfinite_cable_state_above_trace_budget(self) -> None:
        """Refuse the final cable vector even when the full trace cannot be retained."""
        with (
            np.errstate(over="ignore"),
            pytest.raises(ModelSimulationFailure) as refused,
        ):
            simulate_model(
                "RallCableNeuron",
                dt=20.0,
                duration=40.0,
                protocol="ramp",
                current=1.7e308,
                param_overrides={
                    "n_comp": RAW_ELEMENT_BUDGET // 2 + 1,
                    "v_rest": 1e308,
                    "g_ratio": 0.0,
                },
                use_fast_path=False,
            )
        detail = refused.value.to_public_detail()
        diagnostic = detail.pop("diagnostic")
        assert detail == {
            "error": "model_simulation_failed",
            "model": "RallCableNeuron",
            "backend": "python",
            "step": 1,
            "time_ms": 20.0,
        }
        assert diagnostic in {
            "final state 'v' became non-finite",
            "model step could not produce a finite result",
        }

    def test_intermediate_overflow_raises_with_step_and_time(self) -> None:
        """Preserve the real overflow cause while reporting an authored step failure."""
        with pytest.raises(ModelSimulationFailure) as info:
            simulate_model(
                "HodgkinHuxleyNeuron",
                protocol="ramp",
                current=1e300,
                duration=5.0,
                use_fast_path=False,
            )
        failure = info.value
        assert failure.model == "HodgkinHuxleyNeuron"
        assert failure.backend == "python"
        assert failure.step > 0
        # One Hodgkin-Huxley step() is a 1 ms macro step of 0.01 ms sub-steps,
        # so the failing step started at step × 1 ms, not step × 0.01 ms.
        assert failure.time_ms == pytest.approx(failure.step * 1.0)
        assert failure.diagnostic == "model step could not produce a finite result"
        assert isinstance(failure, RuntimeError)
        assert isinstance(failure.__cause__, FloatingPointError)
        assert isinstance(failure.__cause__.__cause__, OverflowError)
        detail = failure.to_public_detail()
        assert detail["error"] == "model_simulation_failed"
        assert detail["step"] == failure.step

    def test_rust_backend_non_finite_voltage_is_a_failure_not_zero(self) -> None:
        """Report the first invalid native voltage sample with its step and physical time.

        A constant drive of 1e6 overflows the native nonlinear integrate-and-fire
        model a few steps in. The engine's own trace for the same drive names the
        first invalid sample, which lies after step zero, so the reported time is
        that step times the model's 0.1 ms step rather than the index itself.
        """
        engine = require_engine()
        with pytest.raises(ModelSimulationFailure) as info:
            simulate_model("NonlinearLIFNeuron", duration=2.0, current=1e6)
        native = engine.py_batch_simulate("NonlinearLIFNeuron", 20, np.full(20, 1e6))
        voltages = native["voltages"]
        first = int(np.argmin(np.isfinite(voltages)))
        assert first > 0
        assert not math.isfinite(float(voltages[first]))
        assert (info.value.backend, info.value.step) == ("rust", first)
        assert info.value.time_ms == pytest.approx(first * 0.1)
        assert "'v'" in info.value.diagnostic


class TestSuccessfulRuns:
    """Compare admitted runs with direct model loops and expose incomplete state custody."""

    def test_valid_nondefault_adaptive_threshold_run_matches_reference_loop(self) -> None:
        """Match every recorded voltage and spike to the same nondefault direct model loop."""
        result = simulate_model(ATIF, param_overrides=ATIF_OVERRIDES, current=20.0, duration=100.0)
        receipt = result["effective_inputs"]
        assert receipt["schema_version"] == RECEIPT_SCHEMA_VERSION
        assert receipt["backend"] == "python"
        assert receipt["overrides_applied"] == sorted(ATIF_OVERRIDES)
        assert (receipt["dt"], receipt["dt_source"]) == (0.1, "model_default")
        expected = {f.name: f.default for f in dataclasses.fields(AdaptiveThresholdIFNeuron)}
        expected.update(ATIF_OVERRIDES)
        assert receipt["parameters"] == expected
        assert receipt["drive"] == {"step_parameter": "current", "kind": "float"}
        assert receipt["state_recording"] == {"recorded": ["v", "theta"], "excluded": []}
        assert receipt["steps_truncated"] is False

        reference = AdaptiveThresholdIFNeuron(**ATIF_OVERRIDES)
        drive = model_drive_contract(ATIF, reference)
        assert receipt["drive"] == {"step_parameter": drive.parameter, "kind": drive.kind}
        spikes: list[int] = []
        expected_v: list[float] = []
        for t in range(1000):
            if reference.step(20.0):
                spikes.append(t)
            expected_v.append(reference.v)
        assert result["spikes"] == spikes
        assert result["spike_count"] == len(spikes) > 0
        assert result["n_steps"] == 1000
        assert all(math.isfinite(v) for v in result["states"]["v"])
        assert result["states"]["v"] == expected_v

    @pytest.mark.parametrize("model", ["GLMNeuron", "AmariNeuralField"])
    def test_undeclared_vector_state_is_reported_not_zeroed(
        self, model: str, tmp_path: Path
    ) -> None:
        """Refuse untimed models; report actual vector mutation if its descriptor is missing.

        The field model runs in a real installation whose own copy of its
        descriptor has been removed, so the real reader finds no file and the
        real field steps move its state.
        """
        if model == "GLMNeuron":
            with pytest.raises(ModelInputError, match="model timestep profile is unavailable"):
                simulate_model(model, duration=1.0, use_fast_path=False)
            return
        source, descriptor = installation_with_descriptors(
            tmp_path / "installation", model, real_files=_LAYOUT_MODULES
        )
        descriptor.unlink()
        answer = run_in_installation(source, _UNDECLARED_RUN, model)
        assert Path(answer["catalogue"]).is_relative_to(source)
        assert answer["states"] == {}
        layout = answer["state_layout"]
        assert layout["source"] == "undeclared"
        assert layout["complete"] is False
        assert "u" in layout["undeclared_mutable"]
        assert "the model declares no state layout" in layout["incomplete_reasons"]
        assert answer["state_recording"] == {"recorded": [], "excluded": []}

    def test_rust_fast_path_receipt_declares_unexported_state(self) -> None:
        """Label the native packet's missing adaptation state instead of claiming full custody.

        The run is compared with the engine's own trace for the same 20 steps
        and drive, which spikes twice.
        """
        engine = require_engine()
        result = simulate_model("AdExNeuron", duration=2.0, current=5000.0)
        native = engine.py_batch_simulate("AdExNeuron", 20, np.full(20, 5000.0))
        assert result["n_steps"] == 20
        assert result["raw"]["states"]["v"] == native["voltages"].tolist()
        receipt = result["effective_inputs"]
        assert receipt["backend"] == "rust"
        assert receipt["overrides_applied"] == []
        assert receipt["state_recording"]["recorded"] == ["v"]
        assert {"name": "w", "reason": "not exported by the Rust batch backend"} in receipt[
            "state_recording"
        ]["excluded"]
        assert result["spikes"] == native["spikes"].tolist()
        assert len(result["spikes"]) == 2

    def test_overrides_bypass_the_rust_fast_path(self) -> None:
        """Execute overridden parameters in Python when the native batch cannot transport them.

        The same request without the override runs natively, so the Python
        receipt is the override's doing rather than an absent engine.
        """
        require_engine()
        native = simulate_model("AdExNeuron", duration=2.0)
        assert native["effective_inputs"]["backend"] == "rust"
        result = simulate_model("AdExNeuron", param_overrides={"tau_w": 80.0}, duration=2.0)
        assert result["effective_inputs"]["backend"] == "python"
        assert result["effective_inputs"]["parameters"]["tau_w"] == 80.0

    @pytest.mark.parametrize(
        ("dt", "duration", "truncated"),
        [(1e-200, 1e200, True), (0.125, 0.4375, False), (0.125, 0.5, True)],
    )
    def test_bounded_catalogue_run_preserves_its_complete_step_contract(
        self, dt: float, duration: float, truncated: bool
    ) -> None:
        """Preserve actual model states and report truncation only for a missing full step."""
        result = simulate_model(
            "GatedLIFNeuron", dt=dt, duration=duration, current=0.1, max_steps=3
        )
        assert result["effective_inputs"]["steps_truncated"] is truncated
        assert result["n_steps"] == 3
        assert result["raw"]["drive"] == [0.1, 0.1, 0.1]
        assert result["raw"]["states"]["v"] == pytest.approx([0.1, 0.19, 0.271])
        assert result["final_state"]["v"] == pytest.approx(0.271)

    def test_step_cap_is_declared_as_truncation(self) -> None:
        """Report the capped step count and display projection separately from requested duration.

        The native engine runs the capped prefix of a billion-millisecond request.
        """
        require_engine()
        result = simulate_model("AdExNeuron", duration=1e9)
        assert result["effective_inputs"]["backend"] == "rust"
        assert result["n_steps"] == MAX_STEPS
        assert result["effective_inputs"]["steps_truncated"] is True
        assert result["effective_inputs"]["display_points"] == result["display"]["point_count"]
        assert result["display"]["point_count"] <= 5_000
        assert result["display"]["method"] == "bucket-extrema"

    @pytest.mark.parametrize(
        "value",
        [
            40,
            40.0,
            2**53 + 1,
            2**63 - 1,
            -(2**53 + 1),
            10**400,
            np.int64(2**53 + 1),
            np.uint64(2**64 - 1),
        ],
    )
    @pytest.mark.parametrize(
        "model,field", [("IntegerQIFNeuron", "v_threshold"), ("PoissonNeuron", "seed")]
    )
    def test_resolver_applies_integer_override_exactly(
        self, model: str, field: str, value: int | float
    ) -> None:
        """Preserve original integers before model-domain or constructor admission."""
        inputs = resolve_model_run_inputs(model, {field: value}, None)
        assert inputs.constructor_kwargs[field] == value
        assert type(inputs.constructor_kwargs[field]) is int
        assert inputs.dt == 1.0
        assert inputs.effective_parameters()[field] == value
