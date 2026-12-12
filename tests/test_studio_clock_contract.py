# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio drive and constructor admission

"""Exercise model timing through the public experiment and drive contracts."""

from __future__ import annotations

import json

import numpy as np
import pytest

from sc_neurocore.network import Network, Population, RateMonitor
from sc_neurocore.neurons.models.poisson import PoissonNeuron
from sc_neurocore.neurons.equation_builder import EquationNeuron
from sc_neurocore.neurons.fixed_point_lif import FixedPointLFSR
from sc_neurocore.studio.model_run_contract import (
    DIAGNOSTIC_LIMIT,
    ModelInputError,
    bounded_diagnostic,
    model_drive_contract,
    model_parameter_contracts,
    resolve_model_run_inputs,
)
from sc_neurocore.studio.models import simulate_model


def test_equation_parameters_and_input_are_distinct() -> None:
    """Resolve the flexible unit-aware timestep separately from the injected input."""
    controls = model_parameter_contracts(EquationNeuron)
    assert controls.overridable["dt"].default == 0.1
    assert controls.overridable["dt"].kind == "float"
    assert controls.overridable["substeps"].kind == "int"
    assert "non-numeric" in controls.unsupported["equations"]
    drive = model_drive_contract("EquationNeuron", EquationNeuron)
    assert drive.parameter == "I"
    equation = EquationNeuron({"v": "I"}, state={"v": 0.0}, dt=0.125)
    equation.step(**{drive.parameter: 2.0})
    assert equation.state["v"] == pytest.approx(0.25)


def test_studio_distinguishes_a_network_and_a_clocked_source_from_a_driven_neuron() -> None:
    """A container takes populations and a register advances without a drive."""
    controls = model_parameter_contracts(Network)
    assert "objects" not in controls.overridable
    assert controls.overridable["seed"].kind == "int"
    with pytest.raises(ModelInputError, match="no step") as absent:
        model_drive_contract("Network", Network)
    assert absent.value.field == "step"
    with pytest.raises(ModelInputError, match="no drive input") as clocked:
        model_drive_contract("FixedPointLFSR", FixedPointLFSR)
    assert clocked.value.field == "step"


def test_overrides_must_name_constructor_fields() -> None:
    """Reject a sequence or a non-text key without implicitly discarding its value."""
    for invalid, reason in [
        (json.loads('[["dt",0.01]]'), "mapping"),
        (dict(enumerate([0.01])), "strings"),
    ]:
        with pytest.raises(ModelInputError, match=reason) as error:
            resolve_model_run_inputs("JansenRitUnit", invalid, None)
        assert error.value.field == "params"


def test_clock_errors_keep_their_field_and_bound_local_diagnostics() -> None:
    """Bound long unknown keys in local logs and preserve short timing errors."""
    with pytest.raises(ModelInputError, match="positive finite") as invalid:
        resolve_model_run_inputs("JansenRitUnit", None, 0.0)
    assert invalid.value.field == "dt"
    assert bounded_diagnostic(invalid.value) == f"ModelInputError: {invalid.value}"
    with pytest.raises(ModelInputError) as unknown:
        resolve_model_run_inputs("JansenRitUnit", {"duration" * 128: 10.0}, None)
    text = bounded_diagnostic(unknown.value)
    assert text.startswith("ModelInputError: params.duration")
    assert len(text) == DIAGNOSTIC_LIMIT
    assert text.endswith("...")


def test_only_a_sine_drive_can_have_a_baseline() -> None:
    """Compare each biased drive sample to the independently evaluated sine."""
    with pytest.raises(ModelInputError, match="sine") as error:
        simulate_model("AdExNeuron", dt=0.1, duration=1.0, current=2.0, bias=0.5)
    assert error.value.field == "bias"
    result = simulate_model(
        "AdExNeuron",
        dt=0.1,
        duration=1.0,
        protocol="sine",
        frequency_hz=250.0,
        current=2.0,
        bias=0.5,
    )
    assert result["effective_inputs"]["bias"] == 0.5
    expected = 0.5 + 2 * np.sin(np.arange(10) * 0.1 * 2 * np.pi * 250 / 1000)
    np.testing.assert_allclose(result["raw"]["drive"], expected, rtol=1e-14)


def test_rate_monitor_default_counts_a_complete_bin_of_population_events() -> None:
    """Recover integer bin width even when the population hint is type-checking only."""
    controls = model_parameter_contracts(RateMonitor)
    assert "population" in controls.unsupported
    width = controls.overridable["bin_ms"]
    assert width.kind == "int" and width.default == 10
    population = Population(PoissonNeuron, 2)
    monitor = RateMonitor(population)
    count = 0
    for tick in range(10):
        events = population.step_all(np.array([0.0, 1000.0]))
        count += int(events.sum())
        monitor.record(events, tick)
        if tick < 9:
            assert monitor.rate.size == 0
    assert 0 < count < 10
    assert monitor.t.tolist() == [9]
    assert monitor.rate.tolist() == pytest.approx([count / (population.n * width.default / 1000)])
