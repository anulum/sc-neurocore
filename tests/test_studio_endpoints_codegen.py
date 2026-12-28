# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio endpoints codegen

"""The export endpoints: what they return, and what they refuse."""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from tests.studio_endpoints_support import (
    MODEL,
)
from tests.studio_endpoints_support import client as client
from tests.test_studio_analysis_jobs import _poll_job_completed

from tools.host_limits import time_limit


class TestCodegenEndpoint:
    """The Studio code-export endpoint."""

    def test_codegen_model(self, client: TestClient) -> None:
        """A model export pins the request and embeds the experiment hash and a replay script."""
        r = client.post(
            "/api/codegen",
            json={
                "mode": "model",
                "model_name": MODEL,
                "params": {},
                "dt": 0.1,
                "duration": 100,
                "current": 10,
                "protocol": "step",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["request"] == {
            "name": MODEL,
            "params": {},
            "dt": 0.1,
            "duration": 100.0,
            "current": 10.0,
            "protocol": "step",
            "frequency_hz": 10.0,
            "trial": "replay",
        }
        assert data["experiment_sha256"] in data["script"]
        assert "replay_pack" in data["replay_script"]
        # The script goes through the contract instead of guessing a step call.
        assert "step(current=" not in data["script"]

    @pytest.mark.parametrize(
        "part",
        [
            {"equations": ["dv/dt = (("]},
            {"equations": ["dv/dt = -v / tau"]},
            {"threshold": "v >"},
            {"threshold": "w > 1"},
            {"threshold": "v > 1", "reset": "v = open(v)"},
            {"equations": ["dv/dt = 1 / (I - 5)"], "current": 5.0},
            {
                "equations": ["dv/dt = 1 / (I - 5)"],
                "current": 5.0,
                "protocol": "step",
                "duration": 0.2,
            },
        ],
        ids=[
            "text",
            "symbol",
            "threshold text",
            "threshold symbol",
            "reset text",
            "first drive",
            "first drive of a protocol",
        ],
    )
    def test_codegen_gives_the_reason_of_the_run(
        self, client: TestClient, part: dict[str, object]
    ) -> None:
        """No script is handed out for equations whose every run fails in the first step."""
        request = {"equations": ["dv/dt = I"], "duration": 5, **part}
        run = client.post("/api/simulate", json=request)
        assert run.status_code == 422
        exported = client.post("/api/codegen", json={"mode": "ode", **request})
        assert (exported.status_code, exported.json()) == (422, run.json())
        assert exported.json() != {"detail": "Invalid input"}

    @pytest.mark.parametrize(
        ("equation", "protocol", "step"),
        [("dv/dt = 1 / (I - 5)", "step", 10), ("dv/dt = 10 / (1 - v)", "constant", 1)],
    )
    def test_codegen_exports_a_run_that_fails_later(
        self, client: TestClient, equation: str, protocol: str, step: int
    ) -> None:
        """The drive or the state reaches the pole in a later step, which the script shows."""
        request = {
            "equations": [equation],
            "current": 5.0,
            "protocol": protocol,
            "duration": 5,
        }
        failed = client.post("/api/simulate", json=request)
        assert (failed.status_code, failed.json()["detail"]["step"]) == (422, step)
        exported = client.post("/api/codegen", json={"mode": "ode", **request})
        assert exported.status_code == 200, exported.text

    def test_codegen_refuses_a_model_that_cannot_be_constructed(self, client: TestClient) -> None:
        """No script is handed out for parameters that the constructor of the model refuses."""
        request = {"name": "AiharaMapNeuron", "params": {"k": 1.0}, "duration": 5}
        run = client.post("/api/models/simulate", json=request)
        assert run.json()["detail"]["field"] == "constructor"
        exported = client.post("/api/codegen", json={"mode": "model", **request})
        assert (exported.status_code, exported.json()) == (422, run.json())
        accepted = {**request, "params": {"k": 0.5}}
        assert client.post("/api/codegen", json={"mode": "model", **accepted}).status_code == 200

    def test_codegen_ode(self, client: TestClient) -> None:
        """An ODE export pins the equations and the initial state."""
        r = client.post(
            "/api/codegen",
            json={
                "mode": "ode",
                "equations": ["dv/dt = I"],
                "params": {},
                "init": {"v": 0},
                "dt": 0.1,
                "duration": 100,
                "current": 10,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["request"]["equations"] == ["dv/dt = I"]
        assert data["request"]["init"] == {"v": 0.0}
        assert "script" in data

    @pytest.mark.parametrize(
        ("mode", "request_body"),
        [
            (
                "ode",
                {
                    "equations": ["dv/dt = 0.01 * I"],
                    "threshold": "v > 1",
                    "reset": "v = 0",
                    "duration": 10_000.1,
                    "dt": 0.1,
                    "current": 1.0,
                },
            ),
            (
                "model",
                {"name": "GatedLIFNeuron", "duration": 100_001.0, "dt": 1.0, "current": 3.0},
            ),
        ],
    )
    def test_the_long_run_of_a_job_is_exported(
        self, tmp_path: Path, mode: str, request_body: dict[str, Any]
    ) -> None:
        """The script and the line for a notebook compute the experiment that the job ran."""
        with TestClient(
            create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))),
            base_url="http://127.0.0.1",
            headers={"sec-fetch-site": "none"},
        ) as studio:
            job = studio.post(
                "/api/analysis/jobs", json={"analysis": "simulate", "payload": request_body}
            )
            assert job.status_code == 200, job.text
            record = _poll_job_completed(
                studio, job.json()["status_route"], timeout_s=time_limit(60.0)
            )
            answer = studio.post("/api/codegen", json={"mode": mode, **request_body})
        assert answer.status_code == 200, answer.text
        exported, measured = answer.json(), record["result"]
        assert exported["experiment_sha256"] == measured["cache"]["key"]
        script, line = tmp_path / "script.py", tmp_path / "line.py"
        script.write_text(exported["script"], encoding="utf-8")
        line.write_text(exported["oneliner"], encoding="utf-8")
        for rerun in (runpy.run_path(str(script))["result"], runpy.run_path(str(line))["r"]):
            assert rerun["n_steps"] == measured["n_steps"] == 100_001
            assert rerun["spike_count"] == measured["spike_count"] > 0
            assert rerun["final_state"] == measured["final_state"]

    def test_a_run_within_the_limit_keeps_the_digest_of_the_simulation(
        self, client: TestClient
    ) -> None:
        """An ordinary script resolves without a stated limit, as the simulation route does."""
        request = {"equations": ["dv/dt = I"], "duration": 5.0, "dt": 0.1, "current": 1.0}
        run = client.post("/api/simulate", json=request).json()
        exported = client.post("/api/codegen", json={"mode": "ode", **request}).json()
        assert exported["experiment_sha256"] == run["cache"]["key"]
        assert "resolve_experiment(REQUEST)" in exported["script"]
        assert "max_steps" not in exported["script"] + exported["oneliner"]

    def test_codegen_refuses_a_run_that_not_even_a_job_computes(self, client: TestClient) -> None:
        """The limit of a job is the limit of a script, and no route is recommended."""
        request = {"equations": ["dv/dt = I"], "duration": 200_000.1, "dt": 0.1}
        refused = client.post("/api/codegen", json={"mode": "ode", **request})
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"] == {
            "error": "experiment_rejected",
            "field": "duration",
            "reason": (
                "2000001 steps exceed the limit of 2000000 for one run of a job; "
                "the run is not shortened, reduce duration or increase dt"
            ),
            "execution_mode": "refused",
            "recommended_route": None,
        }

    def test_codegen_requires_the_mode_discriminator(self, client: TestClient) -> None:
        """An export without its mode is rejected with 422."""
        r = client.post("/api/codegen", json={"model_name": MODEL, "duration": 10})
        assert r.status_code == 422

    def test_codegen_rejects_a_field_of_the_other_branch(self, client: TestClient) -> None:
        """An export with a field of the other mode is rejected with 422."""
        r = client.post(
            "/api/codegen",
            json={"mode": "model", "model_name": MODEL, "equations": ["dv/dt = I"]},
        )
        assert r.status_code == 422

    def test_codegen_refuses_an_experiment_the_contract_rejects(self, client: TestClient) -> None:
        """An export of a rejected experiment is refused with 422."""
        r = client.post(
            "/api/codegen",
            json={"mode": "model", "model_name": MODEL, "params": {"not_a_parameter": 1.0}},
        )
        assert r.status_code == 422
        detail = r.json()["detail"]
        assert detail["error"] in {"invalid_model_input", "experiment_rejected"}

    def test_codegen_refuses_an_unknown_model_instead_of_exporting_it(
        self, client: TestClient
    ) -> None:
        """An export of an unknown model is refused with 422."""
        r = client.post(
            "/api/codegen",
            json={"mode": "model", "model_name": "NoSuchNeuronExistsHere"},
        )
        assert r.status_code == 422


class TestReplayPackEndpoint:
    """The Studio replay-pack export endpoint."""

    def test_pack_size_refusal_has_actionable_detail(self, client: TestClient) -> None:
        """A pack over the real size limit is refused with its reason, not a generic error.

        Eighteen equations over the longest synchronous run, 100 000 steps,
        stay inside the raw-trace element budget, so every trace is complete,
        and their pack is larger than the 32 MiB limit; sixteen come to about
        29 MB and are exported.
        """
        response = client.post(
            "/api/export/replay-pack",
            json={
                "mode": "ode",
                "equations": [f"dv{index}/dt = -v{index} + I" for index in range(18)],
                "duration": 10_000,
                "dt": 0.1,
                "current": 10,
            },
        )
        assert response.status_code == 422
        assert response.json()["detail"] == {
            "error": "replay_refused",
            "stage": "schema",
            "reason": "replay pack exceeds the file size limit",
            "differences": [],
        }

    def test_the_pack_seals_the_experiment_and_its_expectation(self, client: TestClient) -> None:
        """The replay pack seals the experiment identity, expectation, environment and runner."""
        r = client.post(
            "/api/export/replay-pack",
            json={
                "mode": "model",
                "model_name": MODEL,
                "dt": 0.1,
                "duration": 100,
                "current": 10,
                "protocol": "step",
            },
        )
        assert r.status_code == 200
        pack = r.json()
        assert pack["schema_version"] == "studio.replay-pack.v3"
        assert len(pack["experiment_identity_sha256"]) == 64
        assert pack["expectation"]["n_steps"] == 1000
        assert pack["expectation"]["spikes"] == sorted(pack["expectation"]["spikes"])
        assert pack["environment"]["package_version"]
        assert "replay_pack" in pack["runner"]["command"]
        # A saved pack is a JSON document: it must survive the round trip the
        # browser download and the Python runner put it through.
        assert json.loads(json.dumps(pack)) == pack

    def test_the_pack_matches_the_simulation_the_same_request_produces(
        self, client: TestClient
    ) -> None:
        """The pack's expectation matches the simulation of the same request."""
        body = {
            "mode": "model",
            "model_name": MODEL,
            "dt": 0.1,
            "duration": 100,
            "current": 10,
            "protocol": "step",
        }
        pack = client.post("/api/export/replay-pack", json=body).json()
        run = client.post(
            "/api/models/simulate",
            json={key: value for key, value in body.items() if key != "mode"},
        ).json()

        assert pack["expectation"]["spikes"] == run["spikes"]
        assert pack["expectation"]["final_state"] == run["final_state"]
        assert pack["experiment_sha256"] == run["experiment"]["experiment_sha256"]

    def test_the_pack_endpoint_refuses_a_rejected_experiment(self, client: TestClient) -> None:
        """A replay pack of a rejected experiment is refused with 422."""
        r = client.post(
            "/api/export/replay-pack",
            json={"mode": "model", "model_name": MODEL, "dt": 0.1, "duration": 0.01},
        )
        assert r.status_code == 422
