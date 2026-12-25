# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — the Studio clocks a run by what one step() call lasts

"""A macro-stepping model is timed by its macro step, not by its sub-step.

Hodgkin-Huxley, Connor-Stevens and Wang-Buzsaki advance a fixed macro step of
several ``dt`` sub-steps per ``step()`` call, as their profiles declare
(``numerical.macro_step``). The Studio counted each call as one ``dt``: a
100 ms Hodgkin-Huxley request ran 10 s of model time and reported 6330 Hz
instead of about 60 Hz, and Wang-Buzsaki at 10 µA/cm² reported 14 280 Hz.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from sc_neurocore.studio.experiment_spec import resolve_experiment, run_experiment
from sc_neurocore.studio.model_run_contract import (
    ModelInputError,
    declared_macro_step,
    macro_step_refusal,
    resolve_model_run_inputs,
)
from sc_neurocore.studio.network_graph import available_models, create_population
from sc_neurocore.studio.network_graph_spec import validate_graph
from tests.studio_progress_support import run_isolated_studio_probe

MACRO = {
    "HodgkinHuxleyNeuron": (0.01, 1.0),
    "ConnorStevensNeuron": (0.01, 1.0),
    "WangBuzsakiNeuron": (0.01, 0.5),
}


@pytest.mark.parametrize(
    ("model", "stem", "fault", "reason"),
    [
        (
            "HodgkinHuxleyNeuron",
            "hodgkin_huxley",
            "absent",
            "model timestep profile is unavailable or invalid",
        ),
        (
            "HodgkinHuxleyNeuron",
            "hodgkin_huxley",
            "unreadable",
            "model timestep profile is unavailable or invalid",
        ),
        (
            "HodgkinHuxleyNeuron",
            "hodgkin_huxley",
            "seconds",
            "model macro-step profile does not use milliseconds",
        ),
        (
            "PoissonNeuron",
            "poisson",
            "seconds",
            "model does not declare one constructor timebase in milliseconds",
        ),
    ],
    ids=["absent", "unreadable", "macro-step-unit", "constructor-clock-unit"],
)
def test_catalogue_clock_fault_refuses_execution_and_replay(
    tmp_path: Path, model: str, stem: str, fault: str, reason: str
) -> None:
    """Keep an invalid package clock out of results, replay packs and the job ledger."""
    outcome = run_isolated_studio_probe(
        tmp_path,
        """
import json
import sqlite3
import sys
from pathlib import Path

import sc_neurocore
from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.replay_pack import replay_pack

root = Path.cwd() / "jobs"
schemas = Path(sc_neurocore.__file__).parent / "neurons" / "model_schemas"
name, stem, fault = sys.argv[1:]
paths = [schemas / f"{stem}.{suffix}" for suffix in ("toml", "json")]
contents = {path: path.read_bytes() for path in paths}
body = {"name": name, "dt": 0.01, "duration": 2.0}
if name == "PoissonNeuron":
    body.update(dt=1.0, seed=123)
replay_body = {**body, "mode": "model"}
job_body = {"analysis": "simulate", "payload": body}
graph = {
    "populations": [{"id": "p", "model": name, "count": 1, "neuron_type": "excitatory"}],
    "projections": [], "duration": 2.0, "dt": 0.01,
}

app = create_app(StudioRuntimeSettings(job_root_path=str(root)))
with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
    before = client.post("/api/models/simulate", json=body)
    before.raise_for_status()
    if fault == "absent":
        for path in paths:
            path.unlink()
    elif fault == "unreadable":
        paths[0].write_text("[integration", encoding="utf-8")
    else:
        schema = paths[0].read_text(encoding="utf-8")
        changed = schema.replace('time_unit = "ms"', 'time_unit = "s"').replace(
            'dt_ms = "ms"', 'dt_ms = "s"'
        )
        assert changed != schema
        paths[0].write_text(changed, encoding="utf-8")
    try:
        refused = {}
        for route, request in (
            ("/api/models/simulate", body),
            ("/api/export/replay-pack", replay_body),
            ("/api/characterize", body),
            ("/api/analysis/jobs", job_body),
        ):
            response = client.post(route, json=request)
            refused[route] = [response.status_code, response.json().get("detail")]
        validation = client.post("/api/graph/validate", json=graph)
        validation.raise_for_status()
        graph_verdict = validation.json()
        graph_model_status = client.get(f"/api/graph/models/{name}").status_code
        with sqlite3.connect(f"file:{root / 'job_ledger.sqlite3'}?mode=ro", uri=True) as ledger:
            jobs = ledger.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        legacy = client.post(
            "/api/models/simulate", json={"name": "GatedLIFNeuron", "dt": 0.1, "duration": 0.2}
        )
        legacy.raise_for_status()
    finally:
        for path, data in contents.items():
            path.write_bytes(data)
    restored = client.post("/api/models/simulate", json=body)
    restored.raise_for_status()
    pack = client.post("/api/export/replay-pack", json=replay_body)
    pack.raise_for_status()
print(json.dumps({
    "package": sc_neurocore.__file__, "refused": refused, "graph": graph_verdict,
    "graph_model_status": graph_model_status, "jobs": jobs,
    "same_trace": before.json()["raw"] == restored.json()["raw"], "time": restored.json()["time"],
    "legacy_time": legacy.json()["time"], "replayed": replay_pack(pack.json())["verdict"],
}))
""",
        model,
        stem,
        fault,
    )
    detail = {
        "error": "invalid_model_input",
        "model": model,
        "field": "dt",
        "reason": reason,
    }
    assert outcome["refused"] == {
        "/api/models/simulate": [422, detail],
        "/api/export/replay-pack": [422, detail],
        "/api/characterize": [422, detail],
        "/api/analysis/jobs": [422, {**detail, "error": "invalid_analysis_payload"}],
    }
    assert not outcome["graph"]["valid"]
    assert [issue["field"] for issue in outcome["graph"]["issues"]] == ["populations[0].dt"]
    assert outcome["graph_model_status"] == 404
    assert outcome["jobs"] == 0
    assert outcome["same_trace"] and outcome["time"] == [1.0, 2.0]
    assert outcome["legacy_time"] == [0.1, 0.2]
    assert outcome["replayed"] == "match"


@pytest.mark.parametrize("name", sorted(MACRO))
def test_the_profile_declares_the_macro_step(name: str) -> None:
    """The model profile states the sub-step and the macro step."""
    assert declared_macro_step(name) == MACRO[name]


@pytest.mark.parametrize(
    "name",
    [
        "AdExNeuron",  # one dt per call
        "COBALIFNeuron",  # four stages of one scheme folded into one dt
        "SCWBNMDAMagnesiumBlockNeuron",  # descriptive profile, no runtime macro step
    ],
)
def test_a_model_stepping_once_per_dt_declares_no_macro_step(name: str) -> None:
    """A model that advances once per step declares no macro step."""
    assert declared_macro_step(name) is None
    inputs = resolve_model_run_inputs(name, {}, None)
    assert inputs.step_ms == inputs.dt


@pytest.mark.parametrize("name", sorted(MACRO))
def test_the_run_clock_is_the_macro_step(name: str) -> None:
    """A run's time axis advances by the macro step, not by the sub-step."""
    sub_dt, macro = MACRO[name]
    result = run_experiment(resolve_experiment({"name": name, "duration": 20.0, "current": 10.0}))
    assert result["dt"] == macro
    assert result["n_steps"] == round(20.0 / macro)
    assert result["time"][-1] == pytest.approx(20.0)
    assert result["effective_inputs"]["dt"] == sub_dt
    assert result["effective_inputs"]["step_ms"] == macro
    assert result["experiment"]["numerical"]["step_ms"] == macro


def test_hodgkin_huxley_fires_at_a_physiological_rate() -> None:
    """Hodgkin-Huxley at 10 µA/cm² fires near its physiological rate."""
    # The squid axon at 10 µA/cm² fires repetitively at roughly 60–70 Hz;
    # the Studio reported 6330 Hz while it counted sub-steps as time.
    result = run_experiment(
        resolve_experiment({"name": "HodgkinHuxleyNeuron", "duration": 500.0, "current": 10.0})
    )
    assert 40.0 <= result["stats"]["rate_hz"] <= 100.0


@pytest.mark.parametrize("name", sorted(MACRO))
def test_another_dt_is_refused_because_nothing_declares_its_step(name: str) -> None:
    """A timestep other than the profile's sub-step is refused."""
    sub_dt, macro = MACRO[name]
    with pytest.raises(ModelInputError) as info:
        resolve_model_run_inputs(name, {}, sub_dt * 5)
    assert info.value.field == "dt"
    assert f"{macro:g} ms macro step" in info.value.reason


def test_a_duration_shorter_than_one_macro_step_has_no_complete_step() -> None:
    """A duration below one macro step yields no complete step."""
    with pytest.raises(Exception, match="yields no complete step"):
        resolve_experiment({"name": "HodgkinHuxleyNeuron", "duration": 0.5})


@pytest.mark.parametrize("name", sorted(MACRO))
def test_a_macro_stepping_model_cannot_join_a_network(name: str) -> None:
    """A macro-stepping model is refused for networks and is not offered."""
    assert macro_step_refusal(name) is not None
    assert name not in available_models()
    population = create_population(label="P", model=name, count=2)
    population["id"] = "p"
    graph = {"populations": [population], "projections": [], "duration": 5.0, "dt": MACRO[name][0]}
    errors = validate_graph(graph)
    assert len(errors) == 1, errors
    assert "macro step" in errors[0]
