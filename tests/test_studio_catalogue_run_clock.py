# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio catalogue values equal the default run

"""The catalogue shows the step and parameters that a default run uses.

A descriptor describes a model's source profile. For two models that profile is
not the constructor's: ``LapicqueNeuron`` is described at Lapicque's 0.01 ms
step while its constructor keeps a 1 ms compatibility step, and
``QuadraticIFNeuron`` at Latham's 0.05 ms step with other reset and peak
voltages. The catalogue once showed the source values while a run that set
nothing used the constructor's, a factor of 100 apart for Lapicque. Run-facing
values now come from the default run; the descriptor's stay as ``source_dt``
and ``source_default``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_catalogue import get_model_detail, list_models
from sc_neurocore.studio.model_run_contract import (
    ModelInputError,
    resolve_model_run_inputs,
    validated_model_descriptor,
)
from sc_neurocore.studio.platform import StudioRuntimeSettings

LISTED = {entry["name"]: entry for entry in list_models()}


def _default_run_or_none(name: str) -> Any:
    """Return the inputs of a run with no step and no overrides, or ``None`` if refused."""
    try:
        return resolve_model_run_inputs(name, None, None)
    except ModelInputError:
        return None


@pytest.mark.parametrize("name", sorted(MODEL_MODULES))
def test_catalogue_step_and_defaults_are_those_of_the_default_run(name: str) -> None:
    """List and detail show the default run's ``dt`` and parameter values."""
    descriptor = validated_model_descriptor(name)
    assert descriptor is not None
    detail = get_model_detail(name)
    assert detail is not None
    listed = LISTED[name]
    assert listed["source_dt"] == detail["source_dt"] == descriptor.dt
    declared = {p.name: p.default for p in descriptor.parameters}
    assert {p["name"]: p["source_default"] for p in detail["params"]} == declared
    run = _default_run_or_none(name)
    if run is None:
        # No run starts without explicit inputs, so the declared values stand.
        assert listed["dt"] == descriptor.dt
        return
    assert listed["dt"] == detail["dt"] == run.dt
    values = run.effective_parameters()
    for parameter in detail["params"]:
        value = values.get(parameter["name"])
        if value is not None:
            assert parameter["default"] == value, parameter["name"]


def test_lapicque_shows_its_compatibility_step_and_keeps_the_source_step() -> None:
    """Lapicque's default run steps 1 ms; the descriptor's 0.01 ms stays labelled."""
    detail = get_model_detail("LapicqueNeuron")
    assert detail is not None
    assert (detail["dt"], detail["source_dt"]) == (1.0, 0.01)
    assert (LISTED["LapicqueNeuron"]["dt"], LISTED["LapicqueNeuron"]["source_dt"]) == (1.0, 0.01)


def test_quadratic_if_shows_the_voltages_its_default_run_uses() -> None:
    """The reset and peak voltages a default run uses differ from Latham's."""
    detail = get_model_detail("QuadraticIFNeuron")
    assert detail is not None
    assert (detail["dt"], detail["source_dt"]) == (0.01, 0.05)
    params = {p["name"]: p for p in detail["params"]}
    assert (params["v_reset"]["default"], params["v_reset"]["source_default"]) == (-1.0, -3.0)
    assert params["v_peak"]["default"] == 1.0
    assert params["v_peak"]["source_default"] == pytest.approx(31.0 / 3.0)


def test_a_map_lists_the_clock_of_its_run_not_its_iteration_interval() -> None:
    """A map's list entry carries the Studio clock its run uses, as its detail does."""
    listed = LISTED["AiharaMapNeuron"]
    detail = get_model_detail("AiharaMapNeuron")
    assert detail is not None
    assert listed["dt"] == detail["dt"] == 0.1
    assert listed["source_dt"] == detail["source_dt"] == 1.0


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    """Start the actual Studio routes with private job storage."""
    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as http:
        yield http


@pytest.mark.parametrize("name", ["LapicqueNeuron", "QuadraticIFNeuron"])
def test_submitting_the_shown_values_runs_the_default_run(client: TestClient, name: str) -> None:
    """A client that submits what the catalogue shows gets the run that sets nothing."""
    detail = client.get(f"/api/models/{name}").json()
    kinds = detail["parameter_kinds"]
    shown = {p["name"]: p["default"] for p in detail["params"] if p["name"] in kinds}
    base = {"name": name, "duration": 5.0, "current": 1.0}
    submitted = client.post(
        "/api/models/simulate", json={**base, "dt": detail["dt"], "params": shown}
    )
    default = client.post("/api/models/simulate", json=base)
    assert submitted.status_code == default.status_code == 200, submitted.text
    assert submitted.json()["dt"] == default.json()["dt"] == detail["dt"]
    assert submitted.json()["n_steps"] == default.json()["n_steps"]
    assert submitted.json()["raw"] == default.json()["raw"]
