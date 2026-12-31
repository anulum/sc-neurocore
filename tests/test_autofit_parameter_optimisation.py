# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — test_autofit_parameter_optimisation.py

"""Real neuron parameter recovery and invalid-recording refusals."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from sc_neurocore.autofit import fit
from sc_neurocore.neurons.models.lapicque import LapicqueNeuron


def _record(neuron: LapicqueNeuron, current: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    values = []
    for value in current:
        neuron.step(float(value))
        values.append(neuron.v)
    return np.asarray(values)


def test_fitting_improves_real_neuron_and_replays_parameters() -> None:
    """A non-default physical response is fitted rather than merely ranked."""
    current = np.concatenate((np.zeros(20), np.full(100, 0.12), np.full(80, 0.04)))
    target = _record(LapicqueNeuron(tau=8.0, resistance=2.4, dt=0.5), current)
    baseline = _record(LapicqueNeuron(dt=0.5), current)
    baseline_rmse = float(np.sqrt(np.mean((baseline - target) ** 2)))
    result = fit(target, current, dt=0.5, candidates=["LapicqueNeuron"], top_k=1)[0]
    assert result.params
    assert result.rmse < baseline_rmse * 0.2
    assert np.isfinite(result.combined_score)
    replay = _record(result.model_class(**result.params), current)
    np.testing.assert_array_equal(replay, result.simulated_voltage)
    again = fit(target, current, dt=0.5, candidates=["LapicqueNeuron"], top_k=1)[0]
    assert again.params == result.params
    np.testing.assert_array_equal(again.simulated_voltage, result.simulated_voltage)


def test_exact_default_remains_available_and_unknown_candidate_is_ignored() -> None:
    """An exact baseline is not degraded and unknown candidates keep their API meaning."""
    current = np.full(12, 0.1)
    target = _record(LapicqueNeuron(dt=0.5), current)
    with pytest.warns(RuntimeWarning, match="not_a_neuron is left out of the fit"):
        results = fit(target, current, dt=0.5, candidates=["not_a_neuron", "LapicqueNeuron"])
    assert len(results) == 1
    assert results[0].rmse == 0
    assert results[0].params["dt"] == 0.5
    assert fit(target, current, candidates=[]) == []


@pytest.mark.parametrize(
    "voltage,current",
    [
        (np.array([]), np.array([])),
        (np.zeros(3), np.zeros(2)),
        (np.zeros((2, 2)), np.zeros((2, 2))),
        (np.array([np.nan]), np.ones(1)),
        (np.ones(1), np.array([np.inf])),
        (np.array([1j]), np.ones(1)),
        (np.array(["bad"]), np.ones(1)),
    ],
)
def test_invalid_recordings_fail_before_candidate_iteration(
    voltage: np.ndarray[Any, Any], current: np.ndarray[Any, Any]
) -> None:
    """Invalid recordings raise explicitly even if no candidate model is selected."""
    with pytest.raises(ValueError):
        fit(voltage, current, candidates=[])


@pytest.mark.parametrize(
    "options",
    [
        {"dt": 0.0},
        {"dt": -1.0},
        {"dt": np.nan},
        {"dt": True},
        {"threshold": np.inf},
        {"top_k": 0},
        {"top_k": True},
        {"top_k": 1.5},
        {"candidates": "LapicqueNeuron"},
        {"candidates": [1]},
    ],
)
def test_invalid_fit_controls_are_refused(options: dict[str, Any]) -> None:
    """Fit controls have finite numeric and discrete domains."""
    with pytest.raises(ValueError):
        fit(np.ones(3), np.ones(3), **options)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("Izhikevich2007Neuron", "Izhikevich 2007 candidate state became non-finite"),
        ("LapicqueNeuron", "fit score must be finite"),
    ],
)
@pytest.mark.filterwarnings("ignore:overflow encountered in square:RuntimeWarning")
def test_a_step_that_leaves_the_number_range_gives_no_trace(name: str, reason: str) -> None:
    """A drive beyond the range of a model ends its fit; no value takes the missing one's place."""
    with pytest.warns(RuntimeWarning, match=f"{name} is left out of the fit: {reason}"):
        assert fit(np.zeros(3), np.full(3, -1.7e308), dt=0.1, candidates=[name]) == []


def test_a_model_without_its_own_check_gives_no_infinite_voltage() -> None:
    """The fit looks at every voltage itself, because this model lets it grow without end."""
    name = "StochasticLIFNeuron"
    with pytest.warns(RuntimeWarning, match=f"{name} is left out .* a non-finite voltage"):
        assert fit(np.zeros(3), np.full(3, -1.7e308), dt=100.0, candidates=[name]) == []


def test_non_finite_recording_cost_is_not_reported() -> None:
    """Finite values whose squared residual overflows never produce a non-finite fit."""
    with (
        pytest.warns(RuntimeWarning, match="overflow encountered in square"),
        pytest.warns(RuntimeWarning, match="LapicqueNeuron is left out of the fit"),
    ):
        assert fit(np.full(3, 1e200), np.zeros(3), candidates=["LapicqueNeuron"]) == []
