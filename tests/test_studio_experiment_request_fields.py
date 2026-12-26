# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Fields of a Studio experiment request

"""An experiment request that names a field no run uses is refused, not shortened.

The Python helpers are the way to run an exported experiment without the server. A field that
they dropped would leave a run, a digest and a replay that all agree with each other and not
with the request.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import pytest

from sc_neurocore.studio.api.analysis_guards import (
    run_bifurcation_analysis,
    run_fi_curve_analysis,
    run_frequency_response_analysis,
    run_sensitivity_analysis,
)
from sc_neurocore.studio.api.schemas import (
    BifurcationRequest,
    FICurveRequest,
    FreqResponseRequest,
    SensitivityRequest,
)
from sc_neurocore.studio.experiment_spec import (
    MODEL_REQUEST_FIELDS,
    ODE_REQUEST_FIELDS,
    ExperimentRejected,
    resolve_experiment,
    run_experiment,
    run_model_analysis_sample,
)
from sc_neurocore.studio.replay_pack import build_replay_pack

HELD_STATE: dict[str, Any] = {
    "equations": ["dv/dt = I"],
    "threshold": "v > 0",
    "init": {"v": 1.0},
    "dt": 0.5,
    "duration": 2.0,
    "current": 0.0,
}
MODEL: dict[str, Any] = {"name": "HodgkinHuxleyNeuron", "duration": 1.0, "current": 10.0}
Helper = Callable[[Mapping[str, Any]], object]


@pytest.mark.parametrize("helper", [resolve_experiment, build_replay_pack])
@pytest.mark.parametrize(
    ("field", "value"), [("detection", "crossing"), ("method", "rk4"), ("substeps", 2)]
)
def test_an_option_that_no_run_uses_is_refused_by_its_name(
    helper: Helper, field: str, value: object
) -> None:
    """The state never crosses its threshold, so a dropped option would give four wrong spikes."""
    assert run_experiment(resolve_experiment(HELD_STATE))["spike_count"] == 4
    with pytest.raises(ExperimentRejected) as refusal:
        helper({**HELD_STATE, field: value})
    assert refusal.value.field == field
    assert refusal.value.execution_mode == "refused"
    assert refusal.value.reason == (
        f"an experiment of this kind does not use {field}; "
        f"its fields are {', '.join(ODE_REQUEST_FIELDS)}"
    )


@pytest.mark.parametrize(
    "helper", [resolve_experiment, build_replay_pack, run_model_analysis_sample]
)
def test_a_misspelt_field_of_a_model_is_refused(helper: Helper) -> None:
    """A drive under a wrong name is not replaced by the default drive, and every name is said."""
    with pytest.raises(ExperimentRejected) as refusal:
        helper({**MODEL, "threshold": "v > 0", "drive": 3.0})
    assert refusal.value.field == "drive"
    assert "does not use drive, threshold; " in refusal.value.reason


def test_every_field_of_the_contract_is_accepted() -> None:
    """The fields that the refusal lists are the ones that a request may carry."""
    model: dict[str, Any] = {
        **MODEL,
        "params": {},
        "dt": 0.01,
        "protocol": "sine",
        "frequency_hz": 20.0,
        "seed": None,
        "trial": "replay",
    }
    equations: dict[str, Any] = {
        **HELD_STATE,
        "equations": ["dv/dt = -a * v + 0 * xi"],
        "reset": "v = 0",
        "params": {"a": 0.1},
        "protocol": "sine",
        "frequency_hz": 20.0,
        "seed": 7,
        "trial": "replay",
    }
    assert (set(model), set(equations)) == (set(MODEL_REQUEST_FIELDS), set(ODE_REQUEST_FIELDS))
    assert resolve_experiment(model).source == "model"
    assert resolve_experiment(equations).source == "ode"


@pytest.mark.parametrize(
    "run",
    [{"model_name": "HodgkinHuxleyNeuron", "dt": 0.01}, HELD_STATE],
    ids=["model", "equations"],
)
def test_an_analysis_keeps_the_fields_of_its_sweep_to_itself(run: dict[str, Any]) -> None:
    """The axis of a sweep belongs to the analysis; the run behind it gets only its own fields."""
    short = {**run, "duration": 20.0}
    name = "g_na" if "model_name" in run else "a"
    swept = {**short, "params": {name: 100.0}}
    if "equations" in run:
        swept["equations"] = ["dv/dt = I + 0 * a"]
    curve = run_fi_curve_analysis(FICurveRequest(**short, i_min=0.0, i_max=1.0, i_steps=2))
    assert len(curve["currents"]) == 2
    response = run_frequency_response_analysis(
        FreqResponseRequest(**short, freq_min=100.0, freq_max=200.0, n_freqs=3)
    )
    assert len(response["frequencies_hz"]) == 3
    ranking = run_sensitivity_analysis(SensitivityRequest(**swept))
    assert ranking["randomness"]["kind"] == "none"
    diagram = run_bifurcation_analysis(
        BifurcationRequest(
            **swept, sweep_param=name, sweep_min=90.0, sweep_max=110.0, sweep_steps=5
        )
    )
    assert diagram["randomness"]["kind"] == "none"
