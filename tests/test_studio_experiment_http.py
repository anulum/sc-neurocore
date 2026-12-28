# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio effective experiment contract (HTTP surface)

"""HTTP contract of the experiment specification, cache and randomness.

``POST /api/simulate`` and ``POST /api/models/simulate`` return the resolved
``experiment`` with its digest, cache by that digest only, never cache a fresh
stochastic trial, refuse an oversized synchronous run with a job pointer, and
reject protocol typos and seeds on deterministic models; the analysis job
route accepts ``simulate`` for what the synchronous routes refuse.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from fractions import Fraction
from sys import float_info
from typing import Any

import pytest

fastapi = pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")

from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.experiment_spec import DEFAULT_NOISE_SEED, EXPERIMENT_SCHEMA_VERSION
from sc_neurocore.studio.firing_pattern import classify_firing_pattern
from sc_neurocore.studio.model_run_contract import ModelInputError
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.replay_pack import replay_pack
from sc_neurocore.studio.simulation import spike_statistics
from tools.host_limits import time_limit

ATIF = "AdaptiveThresholdIFNeuron"
MODEL = "/api/models/simulate"
ODE = "/api/simulate"
NOISY = ["dv/dt = -v + I + xi"]


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Run public HTTP requests through a live Studio application lifespan."""
    with TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as test_client:
        yield test_client


def _post(client: TestClient, route: str, body: dict[str, Any]) -> Any:
    return client.post(route, json=body)


@pytest.mark.parametrize(
    ("dt", "duration"),
    [(1.0, 10.0), (1e155, 1e156), (1e-165, 1e-164)],
    ids=["ordinary", "large-clock", "small-clock"],
)
def test_catalogue_spike_statistics_and_replay_use_the_same_interval_grid(
    client: TestClient, dt: float, duration: float
) -> None:
    """Keep event timings, dimensionless variability and replay consistent."""
    request = {
        "name": "GatedLIFNeuron",
        "current": 1.5,
        "protocol": "ramp",
        "params": {"gate_v": 1.0},
        "dt": dt,
        "duration": duration,
    }
    response = client.post(MODEL, json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["spikes"] == [3, 5, 6, 7, 8, 9]
    assert result["stats"]["rate_hz"] == pytest.approx(600.0 / dt, rel=1e-14, abs=0.0)
    assert result["stats"]["isi_mean_ms"] == pytest.approx(1.2 * dt, rel=1e-14, abs=0.0)
    assert result["pattern"]["rate_hz"] == result["stats"]["rate_hz"]
    assert result["stats"]["isi_cv"] == 0.3333
    assert result["pattern"]["pattern"] == "irregular"
    assert result["pattern"]["isi_cv"] == 0.333
    histogram = result["stats"]["isi_histogram"]
    assert histogram["counts"] == [4, 0, 1]
    assert [edge / dt for edge in histogram["edges"]] == pytest.approx([1, 4 / 3, 5 / 3, 2])

    export = client.post("/api/export/replay-pack", json={**request, "mode": "model"})
    assert export.status_code == 200, export.text
    pack = export.json()
    assert pack["expectation"]["statistics"]["isi_cv"] == result["stats"]["isi_cv"]
    assert replay_pack(pack)["verdict"] == "match"


@pytest.mark.parametrize(
    ("dt", "duration"),
    [(1.0, 10.0), (1e155, 1e156)],
    ids=["ordinary", "large-clock"],
)
def test_constant_intervals_keep_usable_histogram_edges(
    client: TestClient, dt: float, duration: float
) -> None:
    """Return the complete tonic train with an ordered physical histogram."""
    response = client.post(
        MODEL, json={"name": "GatedLIFNeuron", "current": 2.0, "dt": dt, "duration": duration}
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["spikes"] == list(range(10))
    assert result["pattern"]["pattern"] == "tonic"
    assert result["stats"]["isi_cv"] == 0.0
    histogram = result["stats"]["isi_histogram"]
    assert histogram["counts"] == [0, 9, 0]
    assert [edge / dt for edge in histogram["edges"]] == pytest.approx([0.5, 5 / 6, 7 / 6, 1.5])


def test_equation_interval_variability_survives_a_large_physical_clock(
    client: TestClient,
) -> None:
    """Keep the authored equation run finite on the same nonuniform event grid."""
    request = {
        "equations": ["dv/dt = gain * I"],
        "params": {"gain": 1e-155},
        "threshold": "v >= 1",
        "reset": "v = v - 1",
        "duration": 1e156,
        "dt": 1e155,
        "protocol": "ramp",
        "current": 1.5,
    }
    response = client.post(ODE, json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["raw"]["spike_indices"] == [3, 5, 6, 7, 8, 9]
    assert result["stats"]["isi_cv"] == 0.3333
    assert result["stats"]["isi_histogram"]["counts"] == [4, 0, 1]


class TestExperimentBlock:
    """Bind HTTP results and replay caching to the resolved experiment."""

    def test_model_response_carries_the_experiment_and_manifest_digest(
        self, client: TestClient
    ) -> None:
        """Return the model identity and bind its digest to the simulation manifest."""
        response = _post(client, MODEL, {"model_name": ATIF, "duration": 5.0})
        assert response.status_code == 200
        data = response.json()
        experiment = data["experiment"]
        assert experiment["schema_version"] == EXPERIMENT_SCHEMA_VERSION
        assert experiment["model"]["class_name"] == ATIF
        assert experiment["randomness"]["kind"] == "none"
        assert data["cache"]["key"] == experiment["experiment_sha256"]
        assert data["run_metadata"]["experiment_sha256"] == experiment["experiment_sha256"]
        assert data["run_metadata"]["trial"] == "replay"

    def test_gui_defaults_and_implicit_defaults_hit_the_same_entry(
        self, client: TestClient
    ) -> None:
        """Resolve explicit UI defaults to the same cached experiment as omission."""
        implicit = _post(client, MODEL, {"model_name": "LapicqueNeuron", "duration": 7.0}).json()
        explicit = _post(
            client,
            MODEL,
            {
                "model_name": "LapicqueNeuron",
                "params": {},
                "duration": 7.0,
                "current": 10.0,
                "protocol": "constant",
                "frequency_hz": 10.0,
                "trial": "replay",
            },
        ).json()
        assert (
            explicit["experiment"]["experiment_sha256"]
            == implicit["experiment"]["experiment_sha256"]
        )
        assert explicit["cache"]["hit"] is True
        assert explicit["raw"] == implicit["raw"]

    def test_changed_sine_frequency_and_dt_are_different_experiments(
        self, client: TestClient
    ) -> None:
        """Change experiment identity and traces when frequency or timestep changes."""
        base = {"model_name": ATIF, "duration": 5.0, "protocol": "sine"}
        ten = _post(client, MODEL, {**base, "frequency_hz": 10.0}).json()
        fifty = _post(client, MODEL, {**base, "frequency_hz": 50.0}).json()
        assert ten["experiment"]["experiment_sha256"] != fifty["experiment"]["experiment_sha256"]
        assert ten["raw"]["drive"] != fifty["raw"]["drive"]
        macro = _post(client, MODEL, {"model_name": ATIF, "duration": 5.0, "dt": 0.1}).json()
        micro = _post(client, MODEL, {"model_name": ATIF, "duration": 5.0, "dt": 0.05}).json()
        assert macro["n_steps"] == 50 and micro["n_steps"] == 100
        assert macro["experiment"]["experiment_sha256"] != micro["experiment"]["experiment_sha256"]

    def test_protocol_typo_is_rejected_on_both_routes(self, client: TestClient) -> None:
        """Reject unknown protocols instead of substituting a supported waveform."""
        for route, body in (
            (MODEL, {"model_name": ATIF, "protocol": "sawtooth"}),
            (ODE, {"equations": ["dv/dt = -v"], "protocol": "sawtooth"}),
        ):
            response = _post(client, route, body)
            assert response.status_code == 422
            assert any(error["type"] == "literal_error" for error in response.json()["detail"])

    def test_unknown_field_is_rejected_on_the_playground_route(self, client: TestClient) -> None:
        """Reject unrecognized equation inputs rather than discarding them."""
        response = _post(client, ODE, {"equations": ["dv/dt = -v"], "rng": 1})
        assert response.status_code == 422


class TestRandomness:
    """Distinguish deterministic refusal, seeded replay and uncached fresh draws."""

    def test_seed_on_deterministic_model_is_experiment_rejected(self, client: TestClient) -> None:
        """Refuse random seeds when the model declares no stochastic behavior."""
        response = _post(client, MODEL, {"model_name": "AdExNeuron", "seed": 5, "duration": 2.0})
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["error"] == "experiment_rejected"
        assert detail["field"] == "seed"
        assert detail["execution_mode"] == "refused"

    def test_catalogue_default_seed_replays_the_same_recorded_trial(
        self, client: TestClient
    ) -> None:
        """Reproduce all samples from the default Poisson seed exposed by the API."""
        body = {"model_name": "PoissonNeuron", "duration": 100.0}
        response = client.post(MODEL, json=body)
        assert response.status_code == 200, response.text
        default = response.json()
        randomness = default["experiment"]["randomness"]
        assert randomness["seed_source"] == "model-default"
        assert default["experiment"]["parameters"]["seed"] == randomness["seed"]

        response = client.post(MODEL, json={**body, "seed": randomness["seed"]})
        assert response.status_code == 200, response.text
        replay = response.json()
        assert replay["experiment"]["randomness"]["seed_source"] == "request"
        assert replay["raw"] == default["raw"]

    @pytest.mark.parametrize(
        ("equation", "kind"),
        [
            ("dv/dt = -v + randn()", "counter-draws"),
            ("dv/dt = -v + randn() + xi", "counter-draws+diffusion-noise"),
        ],
    )
    def test_authored_draws_replay_exactly_with_or_without_diffusion(
        self, client: TestClient, equation: str, kind: str
    ) -> None:
        """Verify the declared randomness source and the full seeded ODE trajectory."""
        body = {"equations": [equation], "duration": 5.0, "trial": "fresh"}
        response = client.post(ODE, json=body)
        assert response.status_code == 200, response.text
        measured = response.json()
        randomness = measured["experiment"]["randomness"]
        assert randomness["kind"] == kind
        assert randomness["seed_source"] == "drawn"
        body = {**body, "trial": "replay", "seed": randomness["seed"]}

        response = client.post(ODE, json=body)
        assert response.status_code == 200, response.text
        replay = response.json()
        assert replay["experiment"]["randomness"]["kind"] == kind
        assert replay["raw"] == measured["raw"]

        response = client.post(ODE, json={**body, "seed": randomness["seed"] ^ 1})
        assert response.status_code == 200, response.text
        assert response.json()["raw"]["states"]["v"] != measured["raw"]["states"]["v"]

    def test_fresh_trials_are_never_cached_and_replay_by_drawn_seed(
        self, client: TestClient
    ) -> None:
        """Draw uncached trials and reproduce an earlier Poisson draw from its seed."""
        body = {"model_name": "PoissonNeuron", "duration": 100.0, "trial": "fresh"}
        first = _post(client, MODEL, body).json()
        second = _post(client, MODEL, body).json()
        assert first["cache"]["hit"] is False and second["cache"]["hit"] is False
        assert first["experiment"]["randomness"]["seed_source"] == "drawn"
        replay = _post(
            client,
            MODEL,
            {
                "model_name": "PoissonNeuron",
                "duration": 100.0,
                "seed": first["experiment"]["randomness"]["seed"],
            },
        ).json()
        assert replay["spikes"] == first["spikes"]
        assert replay["experiment"]["randomness"]["seed_source"] == "request"

    def test_playground_noise_replays_by_seed_and_is_fresh_on_request(
        self, client: TestClient
    ) -> None:
        """Replay diffusion, draw fresh trials and refuse deterministic seeds."""
        seeded = {"equations": NOISY, "duration": 3.0, "seed": 9}
        first = _post(client, ODE, seeded).json()
        assert first["cache"]["hit"] is False
        second = _post(client, ODE, seeded).json()
        assert second["cache"]["hit"] is True
        assert second["raw"]["states"]["v"] == first["raw"]["states"]["v"]
        fresh = _post(client, ODE, {"equations": NOISY, "duration": 3.0, "trial": "fresh"}).json()
        assert fresh["cache"]["hit"] is False
        assert fresh["experiment"]["randomness"]["seed_source"] == "drawn"
        assert fresh["run_metadata"]["trial"] == "fresh"
        default = _post(client, ODE, {"equations": NOISY, "duration": 3.0})
        assert default.status_code == 200, default.text
        assert default.json()["experiment"]["randomness"]["seed_source"] == "playground-default"
        assert default.json()["experiment"]["randomness"]["seed"] == DEFAULT_NOISE_SEED
        replayed = _post(
            client, ODE, {"equations": NOISY, "duration": 3.0, "seed": DEFAULT_NOISE_SEED}
        )
        assert replayed.status_code == 200, replayed.text
        assert replayed.json()["raw"] == default.json()["raw"]
        deterministic_with_seed = _post(client, ODE, {"equations": ["dv/dt = -v"], "seed": 1})
        assert deterministic_with_seed.status_code == 422
        assert deterministic_with_seed.json()["detail"]["error"] == "experiment_rejected"


class TestEquationClassification:
    """Classify the exact experiment a caller asked Studio to run."""

    @pytest.mark.parametrize("frequency", [20.0, 40.0])
    def test_classification_uses_the_requested_sine(
        self, client: TestClient, frequency: float
    ) -> None:
        """Bind the classified events to an independently predicted sampled drive."""
        body = {
            "equations": ["dv/dt = I"],
            "threshold": "v >= 5",
            "reset": "v = 0",
            "duration": 100.0,
            "dt": 0.5,
            "current": 2.0,
            "protocol": "sine",
            "frequency_hz": frequency,
        }
        classified = client.post("/api/classify", json=body)
        ordinary = client.post(ODE, json=body)
        assert classified.status_code == ordinary.status_code == 200, classified.text
        result, expected = classified.json(), ordinary.json()
        drive = [2.0 * math.sin(math.tau * frequency * step * 0.5 / 1000) for step in range(200)]
        assert result["raw"]["drive"] == pytest.approx(drive, abs=1e-13)
        assert result["raw"] == expected["raw"]
        assert result["experiment"] == expected["experiment"]
        assert result["pattern"] == expected["pattern"]
        assert result["spikes"]

    def test_classification_uses_the_requested_seed(self, client: TestClient) -> None:
        """Use each explicit seed for the stochastic trace and its classification."""
        body = {
            "equations": ["dv/dt = xi"],
            "threshold": "v >= 1",
            "reset": "v = 0",
            "duration": 40.0,
            "dt": 0.5,
        }
        traces: list[list[float]] = []
        for seed in (12345, 67890):
            request = {**body, "seed": seed}
            actual = client.post("/api/classify", json=request)
            ordinary = client.post(ODE, json=request)
            assert actual.status_code == ordinary.status_code == 200, actual.text
            result, expected = actual.json(), ordinary.json()
            assert result["raw"] == expected["raw"]
            assert result["pattern"] == expected["pattern"]
            assert result["experiment"]["randomness"]["seed"] == seed
            traces.append(result["raw"]["states"]["v"])
        assert traces[0] != traces[1]

    def test_fresh_classification_returns_a_replayable_seed(self, client: TestClient) -> None:
        """Recreate a fresh classification using the seed returned by the route."""
        request = {"equations": NOISY, "duration": 12.0}
        fresh = client.post("/api/classify", json={**request, "trial": "fresh"})
        assert fresh.status_code == 200, fresh.text
        result = fresh.json()
        randomness = result["experiment"]["randomness"]
        assert randomness["seed_source"] == "drawn"
        assert randomness["effective_trial"] == "fresh"
        replay = client.post("/api/classify", json={**request, "seed": randomness["seed"]})
        assert replay.status_code == 200, replay.text
        assert replay.json()["raw"] == result["raw"]
        assert replay.json()["pattern"] == result["pattern"]

    def test_classification_refuses_a_seed_for_deterministic_equations(
        self, client: TestClient
    ) -> None:
        """Keep the same structured admission refusal as the equation simulation."""
        body = {"equations": ["dv/dt = -v"], "duration": 3.0, "seed": 17}
        classified = client.post("/api/classify", json=body)
        ordinary = client.post(ODE, json=body)
        assert classified.status_code == ordinary.status_code == 422, classified.text
        detail = classified.json()["detail"]
        assert detail == ordinary.json()["detail"]
        assert detail["error"] == "experiment_rejected"
        assert detail["field"] == "seed"


@pytest.mark.parametrize(
    ("route", "config", "sample"),
    [
        (ODE, {"equations": NOISY, "duration": 4.0, "init": {"v": 0.5}}, "states"),
        (
            MODEL,
            {"model_name": "PoissonNeuron", "duration": 128.0, "current": 250.0},
            "spike_indices",
        ),
    ],
    ids=["equation-trace", "catalogue-spikes"],
)
def test_compare_replays_each_requested_seed(
    client: TestClient, route: str, config: dict[str, Any], sample: str
) -> None:
    """Both comparison sides use the same experiment as an ordinary seeded run."""
    left = {**config, "seed": 11}
    right = {**config, "seed": 73}
    compared = client.post("/api/compare", json={"config_a": left, "config_b": right})
    assert compared.status_code == 200, compared.text
    comparison = compared.json()
    for key, requested in (("a", left), ("b", right)):
        ordinary = client.post(route, json={**requested, "current": config.get("current", 10.0)})
        assert ordinary.status_code == 200, ordinary.text
        expected = ordinary.json()
        assert comparison[key]["raw"] == expected["raw"]
        assert comparison[key]["experiment"] == expected["experiment"]
        assert comparison[key]["experiment"]["randomness"]["seed"] == requested["seed"]
    assert comparison["a"]["raw"][sample] != comparison["b"]["raw"][sample]


def test_compare_reports_a_replayable_fresh_draw_and_keeps_legacy_defaults(
    client: TestClient,
) -> None:
    """A fresh comparison side publishes the precise trial it actually executed."""
    catalogue: dict[str, Any] = {"name": "PoissonNeuron", "trial": "fresh"}
    equation: dict[str, Any] = {"equations": NOISY, "trial": "fresh", "duration": 4.0}
    response = client.post("/api/compare", json={"config_a": catalogue, "config_b": equation})
    assert response.status_code == 200, response.text
    compared = response.json()
    for key, config, route in (("a", catalogue, MODEL), ("b", equation, ODE)):
        result = compared[key]
        randomness = result["experiment"]["randomness"]
        assert randomness["effective_trial"] == "fresh"
        assert randomness["seed_source"] == "drawn"
        ordinary = client.post(
            route,
            json={
                "duration": 200.0,
                "current": 10.0,
                **config,
                "trial": "replay",
                "seed": randomness["seed"],
            },
        )
        assert ordinary.status_code == 200, ordinary.text
        assert result["raw"] == ordinary.json()["raw"]
        assert result["n_steps"] == ordinary.json()["n_steps"]


class TestOversizedRuns:
    """Route oversized simulations to jobs without truncating the requested run."""

    @pytest.mark.parametrize(
        ("route", "config"),
        [(ODE, {"equations": ["dv/dt = -v"]}), (MODEL, {"model_name": "AdExNeuron"})],
        ids=["equations", "catalogue"],
    )
    def test_duration_must_fit_one_complete_step(
        self, client: TestClient, route: str, config: dict[str, Any]
    ) -> None:
        """Reject sub-step durations and accept exactly one requested step."""
        rejected = _post(client, route, {**config, "duration": 0.0625, "dt": 0.125})
        assert rejected.status_code == 422, rejected.text
        detail = rejected.json()["detail"]
        assert detail["error"] == "experiment_rejected"
        assert detail["field"] == "duration"
        assert "no complete step" in detail["reason"]

        accepted = _post(client, route, {**config, "duration": 0.125, "dt": 0.125})
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["n_steps"] == 1

    @pytest.mark.parametrize("source", ["ode", "model"])
    @pytest.mark.parametrize("surface", ["simulation", "pack", "notebook", "job"])
    def test_unrepresentable_step_count_is_refused_before_running(
        self, client: TestClient, source: str, surface: str
    ) -> None:
        """Reject finite intervals with too many steps on every run and replay entry point."""
        body: dict[str, Any] = {"duration": 1e200, "dt": 1e-200, "current": 0.0}
        if source == "ode":
            body["equations"] = ["dv/dt = I"]
        else:
            body["name"] = "GatedLIFNeuron"
        if surface == "simulation":
            route = ODE if source == "ode" else MODEL
        elif surface == "job":
            route = "/api/analysis/jobs"
            body = {"analysis": "simulate", "payload": body}
        else:
            route = f"/api/export/replay-{surface}"
            body = {"mode": source, **body}
        response = _post(client, route, body)
        assert response.status_code == 422, response.text
        assert response.json() == {
            "detail": {
                "error": "experiment_rejected",
                "field": "duration",
                "reason": (
                    "duration and dt require more steps than Studio supports; "
                    "reduce duration or increase dt"
                ),
                "execution_mode": "refused",
                "recommended_route": None,
            }
        }

    def test_synchronous_route_refuses_with_a_job_pointer(self, client: TestClient) -> None:
        """Refuse an oversized synchronous run with the route of the job that runs it."""
        response = _post(client, MODEL, {"model_name": "AdExNeuron", "duration": 1e5})
        assert response.status_code == 422
        detail = response.json()["detail"]
        assert detail["error"] == "experiment_rejected"
        assert detail["execution_mode"] == "job_required"
        assert detail["recommended_route"] == "POST /api/analysis/jobs"
        assert "not shortened" in detail["reason"]
        playground = _post(client, ODE, {"equations": ["dv/dt = -v"], "duration": 2e5, "dt": 0.1})
        assert playground.status_code == 422
        assert playground.json()["detail"]["execution_mode"] == "job_required"

    @pytest.mark.parametrize("steps", [100_001, 2_000_001])
    @pytest.mark.parametrize(
        "route",
        [
            "/api/classify",
            "/api/characterize",
            "/api/export/svg",
            "/api/export/replay-pack",
            "/api/export/replay-notebook",
            "/api/compare",
            "/api/multi-simulate",
        ],
    )
    def test_a_route_that_no_job_replaces_recommends_none(
        self, client: TestClient, route: str, steps: int
    ) -> None:
        """No job gives the answer of these routes, so the limit is final."""
        clock = {"dt": 0.1, "duration": steps / 10.0}
        equations = {"equations": ["dv/dt = -v"], **clock}
        body = equations if route == "/api/classify" else {"name": "AdExNeuron", **clock}
        if "replay" in route:
            body["mode"] = "model"
        if route == "/api/compare":
            body = {"config_a": {"name": "AdExNeuron", "duration": 1.0}, "config_b": equations}
        response = client.post(route, json=[body] if route == "/api/multi-simulate" else body)
        assert response.status_code == 422, response.text
        assert response.json()["detail"] == {
            "error": "experiment_rejected",
            "field": "duration",
            "reason": (
                f"{steps} steps exceed the limit of 100000 for this request, which no job runs; "
                "the run is not shortened, reduce duration or increase dt"
            ),
            "execution_mode": "refused",
            "recommended_route": None,
        }

    def test_simulate_job_runs_the_same_contract_asynchronously(self) -> None:
        """Execute the same experiment contract through a real simulate job."""
        with TestClient(
            create_app(StudioRuntimeSettings()),
            base_url="http://127.0.0.1",
            headers={"sec-fetch-site": "none"},
        ) as client:
            submitted = client.post(
                "/api/analysis/jobs",
                json={
                    "analysis": "simulate",
                    "payload": {"model_name": ATIF, "duration": 5.0, "trial": "replay"},
                },
            )
            assert submitted.status_code == 200, submitted.text
            receipt = submitted.json()
            assert receipt["execution_mode"] == "async_job"
            assert receipt["analysis"] == "simulate"
            deadline = time.monotonic() + time_limit(120.0)
            record: dict[str, Any] = {}
            while time.monotonic() < deadline:
                record = client.get(receipt["status_route"]).json()
                if record.get("status") in {"completed", "failed", "cancelled"}:
                    break
                time.sleep(0.05)
            assert record.get("status") == "completed", record
            result = record["result"]
            assert result["experiment"]["schema_version"] == EXPERIMENT_SCHEMA_VERSION
            assert (
                result["run_metadata"]["experiment_sha256"]
                == result["experiment"]["experiment_sha256"]
            )
            assert result["state_layout"]["recorded"] == ["v", "theta"]
            rejected = client.post(
                "/api/analysis/jobs",
                json={"analysis": "simulate", "payload": {"model_name": "AdExNeuron", "seed": 1}},
            )
            assert rejected.status_code == 422


class TestOpenApiContract:
    """Publish accepted experiment fields and their structured refusal schema."""

    def test_experiment_rejection_is_declared(self, client: TestClient) -> None:
        """Declare seed and trial inputs and structured experiment refusal in OpenAPI."""
        document = client.get("/openapi.json").json()
        components = document["components"]["schemas"]
        assert (
            components["ExperimentRejectedDetail"]["properties"]["error"]["const"]
            == "experiment_rejected"
        )
        assert components["SimulateRequest"]["additionalProperties"] is False
        assert set(components["SimulateRequest"]["properties"]) >= {
            "frequency_hz",
            "seed",
            "trial",
            "protocol",
        }
        assert set(components["ModelSimulateRequest"]["properties"]) >= {
            "frequency_hz",
            "seed",
            "trial",
        }
        assert "simulate" in components["AnalysisJobRequest"]["properties"]["analysis"]["enum"]
        schema = document["paths"][ODE]["post"]["responses"]["422"]["content"]["application/json"][
            "schema"
        ]
        assert schema["$ref"].endswith("/ModelRunErrorResponse")


@pytest.mark.parametrize("seed", [9007199254740993, 9223372036854775807])
@pytest.mark.parametrize("source", ["ode", "model", "legacy-model"])
def test_full_domain_diffusion_seed_runs_seals_and_exports_through_real_http(
    client: TestClient, seed: int, source: str
) -> None:
    """Bind exact RNG identity to actual model/ODE execution, cache and replay packs."""
    body: dict[str, Any]
    if source == "ode":
        body = {"equations": NOISY, "duration": 3.0, "seed": seed}
    else:
        body = {
            "model_name": "SCStochasticRateAdaptationNeuron",
            "duration": 200.0,
            "current": 10.0,
            "seed": seed,
        }
        if source == "legacy-model":
            body.pop("seed")
            body["params"] = {"seed": seed}
    route = ODE if source == "ode" else MODEL
    response = client.post(route, json=body)
    assert response.status_code == 200, response.text
    run = response.json()
    assert run["experiment"]["randomness"]["seed"] == seed
    assert isinstance(run["evidence_receipt"], dict)
    if source != "ode":
        from sc_neurocore.neurons.models.sc_stochastic_rate_adaptation import (
            SCStochasticRateAdaptationNeuron,
        )

        reference = SCStochasticRateAdaptationNeuron(seed=seed)
        expected = [index for index in range(run["n_steps"]) if reference.step(10.0)]
        assert run["raw"]["spike_indices"] == expected
        assert run["effective_inputs"]["parameters"]["seed"] == seed
        assert run["experiment"]["parameters"]["seed"] == seed
    replay = client.post(route, json=body)
    assert replay.status_code == 200, replay.text
    assert replay.json()["cache"]["hit"] is True
    assert replay.json()["raw"] == run["raw"]
    exported = client.post(
        "/api/export/replay-pack", json={"mode": "ode" if source == "ode" else "model", **body}
    )
    assert exported.status_code == 200, exported.text
    pack = exported.json()
    assert pack["request"].get("seed", pack["request"].get("params", {}).get("seed")) == seed
    assert pack["experiment"]["randomness"]["seed"] == seed
    from sc_neurocore.studio.replay_pack import replay_pack

    assert replay_pack(pack)["verdict"] == "match"


def test_equation_export_seals_the_last_post_reset_sample(client: TestClient) -> None:
    """Read both final states from the last tick and independently replay the sealed pack."""
    from sc_neurocore.studio.replay_pack import replay_pack

    request = {
        "equations": ["dv/dt = I"],
        "init": {"v": 0.0, "w": 2.0},
        "threshold": "v >= 2",
        "reset": "v = 0; w = w + 1",
        "dt": 1.0,
        "duration": 4.0,
        "current": 1.0,
    }
    expected_initial = {"v": 0.0, "w": 2.0}
    expected_final = {"v": 0.0, "w": 4.0}
    expected_states = {"v": [1.0, 0.0, 1.0, 0.0], "w": [2.0, 3.0, 3.0, 4.0]}
    measured = client.post(ODE, json=request)
    assert measured.status_code == 200, measured.text
    result = measured.json()
    assert result["initial_state"] == expected_initial
    assert result["raw"]["states"] == expected_states
    assert result["raw"]["spike_indices"] == [1, 3]
    assert result["final_state"] == expected_final

    exported = client.post("/api/export/replay-pack", json={**request, "mode": "ode"})
    assert exported.status_code == 200, exported.text
    pack = exported.json()
    expectation = pack["expectation"]
    assert expectation["initial_state"] == expected_initial
    assert expectation["final_state"] == expected_final
    assert {
        name: state["samples"] for name, state in expectation["states"].items()
    } == expected_states
    assert expectation["spikes"] == [1, 3]
    assert replay_pack(pack)["verdict"] == "match"


def test_catalogue_pack_refuses_a_parameter_array(client: TestClient) -> None:
    """Apply the same object contract to the HTTP request and sealed replay input."""
    from sc_neurocore.studio.model_run_contract import ModelInputError
    from sc_neurocore.studio.replay_pack import ReplayRejected, replay_pack

    request = {
        "model_name": ATIF,
        "duration": 2.0,
        "current": 20.0,
        "params": {"tau_m": 7.0},
        "mode": "model",
    }
    original = client.post("/api/export/replay-pack", json=request)
    assert original.status_code == 200, original.text
    pack = original.json()
    assert pack["experiment"]["parameters"]["tau_m"] == 7.0
    assert replay_pack(pack)["verdict"] == "match"

    parameter_pairs = [["tau_m", 7.0]]
    rejected = client.post("/api/export/replay-pack", json={**request, "params": parameter_pairs})
    assert rejected.status_code == 422
    pack["request"]["params"] = parameter_pairs
    with pytest.raises(ReplayRejected) as refused:
        replay_pack(pack)
    assert refused.value.stage == "identity"
    cause = refused.value.__cause__
    assert isinstance(cause, ModelInputError)
    assert cause.field == "params"
    assert cause.reason == "parameter overrides must be a mapping of parameter name to number"


def test_catalogue_pack_preserves_a_read_only_parameter_mapping() -> None:
    """Seal valid read-only overrides as a JSON object without modifying the caller's values."""
    from types import MappingProxyType

    from sc_neurocore.studio.replay_pack import build_replay_pack, replay_pack

    params = MappingProxyType({"tau_m": 7.0})
    pack = build_replay_pack({"name": ATIF, "params": params, "duration": 2.0, "current": 20.0})
    assert pack["request"]["params"] == {"tau_m": 7.0}
    assert isinstance(pack["request"]["params"], dict)
    assert pack["experiment"]["parameters"]["tau_m"] == 7.0
    assert replay_pack(pack)["verdict"] == "match"
    assert dict(params) == {"tau_m": 7.0}


def test_ode_coefficient_named_seed_keeps_its_float64_domain(client: TestClient) -> None:
    """A scalar coefficient named seed remains separate from the exact RNG seed."""
    response = client.post(
        ODE,
        json={
            "equations": ["dv/dt = -v + 0 * seed + xi"],
            "params": {"seed": 1e20},
            "duration": 3.0,
            "seed": 9223372036854775807,
        },
    )
    assert response.status_code == 200, response.text
    experiment = response.json()["experiment"]
    assert experiment["parameters"]["seed"] == 1e20
    assert experiment["randomness"]["seed"] == 9223372036854775807


def test_fi_curve_replays_each_catalogue_point_from_the_requested_seed(
    client: TestClient,
) -> None:
    """Each current starts the same Poisson generator, matching its public step API."""
    from sc_neurocore.neurons.models.poisson import PoissonNeuron

    seed = 73
    samples = 128
    currents = [25.0, 125.0, 225.0]
    response = client.post(
        "/api/fi-curve",
        json={
            "model_name": "PoissonNeuron",
            "dt": 1.0,
            "duration": samples,
            "i_min": currents[0],
            "i_max": currents[-1],
            "i_steps": len(currents),
            "seed": seed,
        },
    )
    assert response.status_code == 200, response.text
    curve = response.json()
    expected = []
    for current in currents:
        model = PoissonNeuron(dt_ms=1.0, seed=seed)
        expected.append(sum(model.step(current) for _ in range(samples)) * 1000 / samples)
    assert curve["currents"] == currents
    assert curve["rates"] == expected
    assert curve["randomness"]["seed"] == seed
    assert curve["randomness"]["seed_source"] == "request"


def test_fi_curve_replays_an_exact_wide_equation_seed(client: TestClient) -> None:
    """Adjacent wide seeds yield distinct measured rates and retain their exact value."""
    config = {
        "equations": NOISY,
        "threshold": "v > 0.8",
        "reset": "v = 0",
        "dt": 0.1,
        "duration": 25,
    }
    currents = [0.25, 0.5, 0.75]
    rates = []
    for seed in (2**53 + 1, 2**53 + 2):
        response = client.post(
            "/api/fi-curve",
            json={
                **config,
                "seed": seed,
                "i_min": currents[0],
                "i_max": currents[-1],
                "i_steps": 3,
            },
        )
        assert response.status_code == 200, response.text
        curve = response.json()
        assert curve["currents"] == currents
        expected = []
        for current in currents:
            run = client.post(ODE, json={**config, "seed": seed, "current": current})
            assert run.status_code == 200, run.text
            expected.append(len(run.json()["spikes"]) * 1000 / 25)
        assert curve["rates"] == expected
        assert curve["randomness"]["seed"] == seed
        rates.append(curve["rates"])
    assert rates[0] != rates[1]


def test_fi_curve_refuses_a_seed_for_deterministic_equations(client: TestClient) -> None:
    """A replay request for a deterministic equation exposes the seed refusal."""
    response = client.post(
        "/api/fi-curve", json={"equations": ["dv/dt = -v + I"], "seed": 73, "i_steps": 2}
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"]["field"] == "seed"


def test_fi_curve_preserves_the_legacy_catalogue_parameter_seed(client: TestClient) -> None:
    """The older constructor override still carries the exact seed into each sample."""
    from sc_neurocore.neurons.models.sc_stochastic_rate_adaptation import (
        SCStochasticRateAdaptationNeuron,
    )

    seed = 2**53 + 1
    currents = [20.0, 80.0]
    duration = 300
    response = client.post(
        "/api/fi-curve",
        json={
            "model_name": "SCStochasticRateAdaptationNeuron",
            "dt": 1.0,
            "duration": duration,
            "params": {"seed": seed},
            "i_min": currents[0],
            "i_max": currents[-1],
            "i_steps": len(currents),
        },
    )
    assert response.status_code == 200, response.text
    curve = response.json()
    expected = []
    for current in currents:
        model = SCStochasticRateAdaptationNeuron(dt=1.0, seed=seed)
        spikes = sum(model.step(current) for _ in range(duration))
        expected.append(1000 * spikes / duration)
    assert curve["currents"] == currents
    assert curve["rates"] == expected
    assert curve["randomness"]["seed"] == seed


@pytest.mark.parametrize(
    "dt", [1e6, 1000 / float_info.max, math.nextafter(1000 / float_info.max, math.inf)]
)
def test_one_bin_rate_survives_classification_and_replay(client: TestClient, dt: float) -> None:
    """The same spike has the same measured rate at both ends of the finite range."""
    body = {
        "equations": ["dv/dt = I"],
        "threshold": "v > 0",
        "reset": "v = 0",
        "current": 1.0,
        "duration": dt,
        "dt": dt,
    }
    rate = float(Fraction(1000) / Fraction(dt))
    for route in (ODE, "/api/classify"):
        response = client.post(route, json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["spikes"] == [0]
        assert result["stats"]["rate_hz"] == result["pattern"]["rate_hz"] == rate
    export = client.post("/api/export/replay-pack", json={**body, "mode": "ode"})
    assert export.status_code == 200, export.text
    pack = export.json()
    assert pack["expectation"]["statistics"]["rate_hz"] == rate
    replay = replay_pack(pack)
    assert replay["verdict"] == "match"
    assert replay["observed"]["statistics"]["rate_hz"] == rate


def test_clock_limits_distinguish_silence_from_unrepresentable_rates() -> None:
    """Refuse an overflowing rate or window before computing a spike histogram."""
    tiny = math.nextafter(1000 / float_info.max, 0.0)
    assert spike_statistics([], tiny, 1)["rate_hz"] == 0.0
    for spikes, steps, dt in [([0], 1, tiny), ([0, 1], 2, float_info.max)]:
        with pytest.raises(ModelInputError) as stats:
            spike_statistics(spikes, dt, steps)
        with pytest.raises(ModelInputError) as pattern:
            classify_firing_pattern(spikes, steps, dt)
        assert stats.value.field == pattern.value.field == "duration"
        assert stats.value.reason == pattern.value.reason


@pytest.mark.parametrize(("steps", "dt"), [(-1, -1.0), (0, 1.0), (1, 0.0)])
def test_observation_needs_a_positive_count_and_step(steps: int, dt: float) -> None:
    """Refuse a backwards clock even when its product would look positive."""
    with pytest.raises(ModelInputError) as stats:
        spike_statistics([], dt, steps)
    with pytest.raises(ModelInputError) as pattern:
        classify_firing_pattern([], steps, dt)
    for error in (stats.value, pattern.value):
        assert error.field == "duration"
        assert "finite and positive" in error.reason


def test_completed_window_must_fit_before_simulation(client: TestClient) -> None:
    """The decimal step grid can include a last bin whose binary endpoint overflows."""
    dt = float_info.max / 431
    assert Fraction(str(float_info.max)) // Fraction(str(dt)) == 431
    assert math.isinf(431 * dt)
    body = {"equations": ["dv/dt = 0"], "duration": float_info.max, "dt": dt}
    for route in (ODE, "/api/classify"):
        response = client.post(route, json=body)
        assert response.status_code == 422, response.text[:300]
        assert response.json()["detail"]["field"] == "duration"
