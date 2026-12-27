# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - TestFit from former test_autofit.py

"""Fit recordings with the neuron models of the package and read which candidates take part."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from sc_neurocore.autofit import fit
from sc_neurocore.neurons.models import HodgkinHuxleyNeuron, LapicqueNeuron


@pytest.mark.parametrize(
    ("name", "current", "reason"),
    [
        ("NoSuchNeuron", 0.0, "no neuron model has this name"),
        ("hodgkin_huxley", 0.0, "no neuron model has this name"),
        ("ThetaNeuron", 0.0, "model must expose an observable voltage v"),
        ("WangBuzsakiNeuron", -1e6, "Wang-Buzsaki"),
    ],
)
def test_a_candidate_that_cannot_be_fitted_is_left_out_with_its_reason(
    name: str, current: float, reason: str
) -> None:
    """The other candidates are still fitted, and the warning says which one is missing."""
    voltage, drive = np.zeros(20), np.full(20, current)
    with pytest.warns(RuntimeWarning, match=f"{name} is left out of the fit: .*{reason}") as told:
        results = fit(voltage, drive, candidates=[name, "LapicqueNeuron"])
    assert [result.model_name for result in results] == ["LapicqueNeuron"]
    assert [warning.filename for warning in told] == [__file__]


def test_a_fit_without_candidates_leaves_no_model_out() -> None:
    """Each of the ten models that a fit tries by itself has a voltage and gives a result."""
    voltage, drive = np.full(12, -65.0), np.zeros(12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        results = fit(voltage, drive, dt=0.1, top_k=20)
    assert {result.model_name for result in results} == {
        "AdExNeuron",
        "AlphaNeuron",
        "ExpIFNeuron",
        "FitzHughNagumoNeuron",
        "HodgkinHuxleyNeuron",
        "Izhikevich2007Neuron",
        "LapicqueNeuron",
        "MorrisLecarNeuron",
        "QuadraticIFNeuron",
        "StochasticLIFNeuron",
    }
    scores = [result.combined_score for result in results]
    assert scores == sorted(scores)


def test_the_model_that_made_a_recording_comes_first() -> None:
    """The recording of a model is matched by its own class, and `top_k` limits the list."""
    cell, drive = LapicqueNeuron(dt=0.5), np.concatenate([np.zeros(10), np.full(30, 0.5)])
    voltage = []
    for value in drive:
        cell.step(float(value))
        voltage.append(cell.v)
    candidates = ["ExpIFNeuron", "LapicqueNeuron"]
    (best,) = fit(np.array(voltage), drive, dt=0.5, candidates=candidates, top_k=1)
    assert best.model_class is LapicqueNeuron
    assert best.rmse == pytest.approx(0.0, abs=1e-6)
    assert best.simulated_voltage == pytest.approx(voltage, abs=1e-6)


def test_a_refused_trial_does_not_end_the_search() -> None:
    """Some parameters in the range make this model overflow; the best valid ones are returned."""
    voltage = np.random.default_rng(0).standard_normal(50) * 0.5
    drive = np.full(50, 0.5)
    (result,) = fit(voltage, drive, dt=0.1, candidates=["HodgkinHuxleyNeuron"])
    replay = HodgkinHuxleyNeuron(**result.params)
    trace = []
    for value in drive:
        replay.step(float(value))
        trace.append(replay.v)
    assert np.isfinite(result.combined_score)
    np.testing.assert_array_equal(result.simulated_voltage, trace)
