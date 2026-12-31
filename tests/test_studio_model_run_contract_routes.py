# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Authored model-run refusals across HTTP consumers

"""Exercise model-run diagnostic producers through their real Studio routes."""

from __future__ import annotations

import hashlib
import importlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.model_identity import schema_for_class
from sc_neurocore.neurons.model_registry import MODEL_MODULES
from sc_neurocore.neurons.models.adaptive_threshold_if import AdaptiveThresholdIFNeuron
from sc_neurocore.neurons.models.leaky_compete_fire import LeakyCompeteFireNeuron
from sc_neurocore.neurons.schema_module_aliases import class_for_schema
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.model_run_contract import model_parameter_contracts
from sc_neurocore.studio.network_graph import create_population
from sc_neurocore.studio.replay_pack import replay_pack
from sc_neurocore.studio.simulation import simulate
from tests.studio_linked_installation import linked_installation, run_in_installation
from tests.studio_model_descriptor_installation import installation_with_descriptors

#: The run contract module, laid out as a real copy in a child installation so that
#: the child's coverage of it counts against this checkout's file.
_RUN_CONTRACT = ("studio/model_run_contract.py",)

#: Post one simulation request to a real installation's Studio API and report the answer.
_SIMULATE_ROUTE = """
import json
import sys

from starlette.testclient import TestClient

from sc_neurocore.neurons import universal_dsl
from sc_neurocore.studio.app import create_app

with TestClient(
    create_app(),
    base_url="http://127.0.0.1",
    raise_server_exceptions=False,
    headers={"sec-fetch-site": "none"},
) as client:
    response = client.post("/api/models/simulate", json=json.loads(sys.argv[1]))
print(json.dumps({
    "origin": universal_dsl.__file__,
    "status": response.status_code,
    "body": response.json(),
}))
"""


def _simulate_in_installation(
    source: Path, storage: Path, request: dict[str, object]
) -> dict[str, Any]:
    """Post ``request`` to the simulation route of the installation at ``source``.

    Parameters
    ----------
    source : Path
        The installation's import root.
    storage : Path
        A directory for the child's Studio storage locations.
    request : dict
        The JSON body of the request.

    Returns
    -------
    dict
        The status and JSON body of the answer.
    """
    answer = run_in_installation(
        source,
        _SIMULATE_ROUTE,
        json.dumps(request),
        environment={
            "SC_NEUROCORE_STUDIO_JOB_ROOT": str(storage / "jobs"),
            "SC_NEUROCORE_STUDIO_PROJECT_ROOT": str(storage / "projects"),
            "SC_NEUROCORE_STUDIO_AUDIT_LOG_PATH": str(storage / "audit.jsonl"),
        },
    )
    assert Path(answer["origin"]).is_relative_to(source)
    return answer


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Serve the production routers under the supported loopback profile."""
    with TestClient(
        create_app(), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as http:
        yield http


def test_equation_step_drive_agrees_in_python_http_and_replay(client: TestClient) -> None:
    """Match the step samples, integrated voltage and replay for the documented waveform."""
    equations = ["dv/dt = I"]
    controls = {"dt": 1.0, "duration": 10.0, "current": 2.0}
    request = {"equations": equations, "protocol": "step", **controls}
    assert client.post("/api/simulate", json={**request, "protocol": "step "}).status_code == 422
    response = client.post("/api/simulate", json=request)
    assert response.status_code == 200, response.text
    python = simulate(
        equations,
        dt=controls["dt"],
        duration=controls["duration"],
        current=controls["current"],
        protocol="step",
    )
    for payload in (response.json(), python):
        assert payload["raw"]["drive"] == [0.0, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 0.0, 0.0]
        assert payload["raw"]["states"]["v"] == [
            0.0,
            0.0,
            2.0,
            4.0,
            6.0,
            8.0,
            10.0,
            12.0,
            12.0,
            12.0,
        ]
    exported = client.post("/api/export/replay-pack", json={"mode": "ode", **request})
    assert exported.status_code == 200, exported.text
    assert replay_pack(exported.json())["verdict"] == "match"


@pytest.mark.parametrize(
    ("duration", "dt", "samples"),
    [
        (math.nextafter(0.3, 0.0), 0.1, 2),
        (0.3, 0.1, 3),
        (math.nextafter(0.3, math.inf), 0.1, 3),
        (0.7, 0.1, 7),
        (0.375, 0.125, 3),
    ],
)
def test_decimal_grid_agrees_in_catalogue_and_equation_runs(
    client: TestClient, duration: float, dt: float, samples: int
) -> None:
    """Use the same complete observation grid at both real simulation entry points."""
    common = {"duration": duration, "dt": dt, "current": 20.0}
    catalogue = client.post(
        "/api/models/simulate", json={"name": "AdaptiveThresholdIFNeuron", **common}
    )
    equation = client.post("/api/simulate", json={"equations": ["dv/dt = I"], **common})
    reference = AdaptiveThresholdIFNeuron(dt=dt)
    voltages = []
    for _ in range(samples):
        reference.step(20.0)
        voltages.append(reference.v)
    for response in (catalogue, equation):
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["experiment"]["steps"]["n_steps"] == result["n_steps"] == samples
        assert result["time"] == pytest.approx([dt * i for i in range(1, samples + 1)])
    assert catalogue.json()["raw"]["states"]["v"] == voltages
    assert equation.json()["final_state"]["v"] == pytest.approx(samples * dt * 20.0)


@pytest.mark.parametrize(
    ("route", "source"),
    [
        ("/api/simulate", {"equations": ["dv/dt = I"]}),
        ("/api/models/simulate", {"name": "GatedLIFNeuron"}),
    ],
)
@pytest.mark.parametrize("current", [0.0, 0.5], ids=["zero-amplitude", "finite-phase"])
def test_extreme_finite_sine_runs_and_replays_on_the_declared_grid(
    client: TestClient, route: str, source: dict[str, object], current: float
) -> None:
    """Retain actual finite drive samples through simulation and a sealed replay."""
    dt = math.ldexp(1.0, -10)
    request = {
        **source,
        "dt": dt,
        "duration": 4 * dt,
        "frequency_hz": math.ldexp(1.0, 1023),
        "protocol": "sine",
        "current": current,
    }
    period_scale = math.ldexp(math.tau / 1000.0, 1013)
    expected = [current * math.sin(period_scale * step) for step in range(4)]
    if current != 0.0:
        assert any(value != 0.0 for value in expected)
    response = client.post(route, json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["raw"]["drive"] == pytest.approx(expected, abs=1e-15)
    if current == 0.0:
        assert result["final_state"]["v"] == 0.0
    mode = "ode" if "equations" in source else "model"
    exported = client.post("/api/export/replay-pack", json={"mode": mode, **request})
    assert exported.status_code == 200, exported.text
    pack = exported.json()
    assert pack["expectation"]["drive_sha256"] == result["experiment"]["protocol"]["drive_sha256"]
    assert replay_pack(pack)["verdict"] == "match"


@pytest.mark.parametrize(
    ("route", "source", "code"),
    [
        ("/api/simulate", {"equations": ["dv/dt = I"]}, "experiment_rejected"),
        ("/api/models/simulate", {"name": "GatedLIFNeuron"}, "invalid_model_input"),
        (
            "/api/precision",
            {"equations": ["dv/dt = I"], "q_format": "Q16.16"},
            "invalid_model_input",
        ),
    ],
)
def test_unrepresentable_sine_phase_is_a_frequency_input_refusal(
    client: TestClient, route: str, source: dict[str, object], code: str
) -> None:
    """Refuse a genuinely overflowing phase before starting a numerical run."""
    result = client.post(
        route,
        json={
            **source,
            "dt": 256.0,
            "duration": 768.0,
            "frequency_hz": math.ldexp(1.0, 1023),
            "protocol": "sine",
            "current": 0.5,
        },
    )
    assert result.status_code == 422, result.text
    detail = result.json()["detail"]
    assert detail["error"] == code
    assert detail["field"] == "frequency_hz"
    assert detail["reason"] == "sine phase exceeds the finite float64 range"
    assert "step" not in detail


@pytest.mark.parametrize(
    ("model", "step_ms"),
    [("HodgkinHuxleyNeuron", 1.0), ("ConnorStevensNeuron", 1.0), ("WangBuzsakiNeuron", 0.5)],
)
@pytest.mark.parametrize("direction", [-math.inf, math.inf], ids=["below", "above"])
def test_macro_clock_rejects_adjacent_substeps_before_execution_or_export(
    client: TestClient, model: str, step_ms: float, direction: float
) -> None:
    """Check both adjacent clocks and replay the exact declared clock."""
    sub_step = 0.01
    body = {"model_name": model, "dt": math.nextafter(sub_step, direction), "duration": 2.0}
    routes: tuple[tuple[str, dict[str, str]], ...] = (
        ("/api/models/simulate", {}),
        ("/api/export/replay-pack", {"mode": "model"}),
        ("/api/characterize", {}),
    )
    for route, envelope in routes:
        response = client.post(route, json={**body, **envelope})
        assert response.status_code == 422, (route, response.text)
        detail = response.json()["detail"]
        assert detail["error"] == "invalid_model_input", (route, detail)
        assert detail["field"] == "dt", (route, detail)
        assert detail["reason"] == (
            f"one step of this model is a {step_ms:g} ms macro step of 0.01 ms "
            "sub-steps; its profile times a step only at dt 0.01 ms, so "
            "another dt cannot be timed"
        )

    exact = {**body, "dt": sub_step}
    run = client.post("/api/models/simulate", json=exact)
    assert run.status_code == 200, run.text
    result = run.json()
    assert result["effective_inputs"]["dt"] == sub_step
    assert result["dt"] == step_ms
    assert result["time"] == [step_ms * i for i in range(1, int(2.0 / step_ms) + 1)]
    exported = client.post("/api/export/replay-pack", json={"mode": "model", **exact})
    assert exported.status_code == 200, exported.text
    pack = exported.json()
    assert pack["expectation"]["drive_sha256"] == result["experiment"]["protocol"]["drive_sha256"]
    assert replay_pack(pack)["verdict"] == "match"


def test_vector_events_follow_the_model_and_are_preserved_on_export(client: TestClient) -> None:
    """Record one event per step with at least one real winning unit."""
    request = {
        "name": "LeakyCompeteFireNeuron",
        "current": 15.0,
        "duration": 10.0,
        "protocol": "step",
    }
    response = client.post("/api/models/simulate", json=request)
    assert response.status_code == 200, response.text
    result = response.json()
    model = LeakyCompeteFireNeuron()
    events = [model.step(sample) for sample in result["raw"]["drive"]]
    expected = [index for index, flags in enumerate(events) if any(flags)]
    assert 0 < len(expected) < len(events)
    assert any(sum(flags) > 1 for flags in events)
    assert result["raw"]["spike_indices"] == expected
    assert result["spike_count"] == len(expected)
    assert result["stats"]["rate_hz"] == 100.0 * len(expected)
    assert result["final_state"]["v"] == model.v

    exported = client.post("/api/export/replay-pack", json={"mode": "model", **request})
    assert exported.status_code == 200, exported.text
    pack = exported.json()
    assert pack["expectation"]["spikes"] == expected
    assert pack["expectation"]["final_state"]["v"] == model.v
    simulator = Path(__file__).resolve().parents[1] / "src/sc_neurocore/studio/model_simulate.py"
    fingerprint = hashlib.sha256(simulator.read_bytes()).hexdigest()
    assert pack["experiment"]["runtime"]["model_simulator_sha256"] == fingerprint
    assert replay_pack(pack)["verdict"] == "match"


def test_vector_run_above_trace_budget_preserves_exact_snapshots(client: TestClient) -> None:
    """A long silent vector run keeps endpoint state and declares the omitted trajectory."""
    units = 32
    steps = 62_501
    response = client.post(
        "/api/models/simulate",
        json={
            "name": "LeakyCompeteFireNeuron",
            "params": {"n_units": units},
            "duration": steps,
            "current": 0.1,
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()
    raw = result["raw"]
    assert raw["included"] is True
    assert len(raw["drive"]) == steps
    assert units * steps > raw["element_budget"]
    assert raw["vector_snapshots_only"] == ["v"]
    assert raw["vector_states"] == {}
    assert raw["spike_indices"] == []
    assert result["initial_state"]["v"] == [0.0] * units
    assert result["final_state"]["v"] == pytest.approx([0.1] * units)
    assert result["state_layout"]["complete"] is False
    assert result["effective_inputs"]["state_recording"]["excluded"] == [
        {"name": "v", "reason": "vector recorded in snapshots only (raw element budget)"}
    ]


@pytest.mark.parametrize(
    ("name", "duration", "current", "params", "state"),
    [
        ("ThresholdLinearRateNeuron", 0.5, 1.0, {}, "r"),
        ("WongWangUnit", 0.5, 0.08, {"sigma": 0.0}, "s1"),
    ],
)
def test_continuous_catalogue_outputs_do_not_create_spikes(
    client: TestClient,
    name: str,
    duration: float,
    current: float,
    params: dict[str, float],
    state: str,
) -> None:
    """Keep observed continuous state while returning no discrete events."""
    response = client.post(
        "/api/models/simulate",
        json={"name": name, "duration": duration, "current": current, "params": params},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    recorded = result["raw"]["states"][state]
    assert len(recorded) > 1
    assert all(value > 0.0 for value in recorded)
    assert result["final_state"][state] == recorded[-1]
    assert result["raw"]["spike_indices"] == []
    assert result["spike_count"] == result["stats"]["rate_hz"] == 0


@pytest.mark.parametrize("route", ["/api/models/simulate", "/api/export/svg"])
def test_constructor_failure_is_an_authored_field_refusal(client: TestClient, route: str) -> None:
    """An actual rejected constructor keeps its field without exposing its exception."""
    response = client.post(
        route,
        json={"model_name": "AdaptiveThresholdIFNeuron", "params": {"theta_rest": -70.0}},
    )
    assert response.status_code == 422
    assert response.json() == {
        "detail": {
            "error": "invalid_model_input",
            "model": "AdaptiveThresholdIFNeuron",
            "field": "constructor",
            "reason": "model constructor rejected the supplied parameters",
        }
    }


@pytest.mark.parametrize("route", ["/api/models/simulate", "/api/export/svg"])
def test_catalogue_overflow_keeps_step_metadata_without_interpreter_text(
    client: TestClient, route: str
) -> None:
    """A real Hodgkin–Huxley overflow is refused without yielding a partial trace."""
    response = client.post(
        route,
        json={
            "model_name": "HodgkinHuxleyNeuron",
            "protocol": "ramp",
            "current": 1e300,
            "duration": 5.0,
            "dt": 0.01,
        },
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["error"] == "model_simulation_failed"
    assert detail["model"] == "HodgkinHuxleyNeuron"
    assert detail["backend"] == "python"
    assert detail["step"] > 0
    assert detail["time_ms"] == pytest.approx(detail["step"] * 1.0)
    assert detail["diagnostic"] == "model step could not produce a finite result"
    assert "OverflowError" not in response.text
    assert "time" not in response.json()


@pytest.mark.parametrize(
    "route", ["/api/simulate", "/api/export/replay-pack", "/api/export/replay-notebook"]
)
@pytest.mark.parametrize(
    ("body", "step", "time_ms", "diagnostic"),
    [
        pytest.param(
            {"equations": ["dv/dt = exp(v)"], "init": {"v": 1000.0}, "duration": 1.0},
            0,
            0.0,
            "'v' became non-finite (inf) after a euler step",
            id="integration",
        ),
        pytest.param(
            {
                "equations": ["dv/dt = I"],
                "threshold": "v > 0.15",
                "reset": "v = exp(1000)",
                "current": 1.0,
                "duration": 0.5,
            },
            1,
            0.1,
            "'v' became non-finite (inf) after reset",
            id="reset",
        ),
        pytest.param(
            {"equations": ["dv/dt = 1 / (1 - v)"], "dt": 1.0, "duration": 3.0},
            1,
            1.0,
            "the equation divides by zero",
            id="division",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:overflow encountered in exp:RuntimeWarning")
def test_equation_failure_keeps_its_authored_diagnostic_before_export(
    client: TestClient,
    route: str,
    body: dict[str, object],
    step: int,
    time_ms: float,
    diagnostic: str,
) -> None:
    """Explain the real integration, reset or expression fault without exporting a run."""
    request = body if route == "/api/simulate" else {"mode": "ode", **body}
    response = client.post(route, json=request)
    assert response.status_code == 422, response.text
    assert response.json() == {
        "detail": {
            "error": "model_simulation_failed",
            "model": "ode",
            "backend": "python",
            "step": step,
            "time_ms": time_ms,
            "diagnostic": diagnostic,
        }
    }


@pytest.mark.parametrize("route", ["/api/models/simulate", "/api/export/svg"])
def test_catalogue_returns_no_trace_when_post_step_state_overflows(
    client: TestClient, route: str
) -> None:
    """A finite first Gated LIF step and a non-finite next state retain the failure clock."""
    response = client.post(
        route,
        json={"name": "GatedLIFNeuron", "current": -1e308, "duration": 3.0},
    )
    assert response.status_code == 422, response.text
    assert response.json() == {
        "detail": {
            "error": "model_simulation_failed",
            "model": "GatedLIFNeuron",
            "backend": "python",
            "step": 1,
            "time_ms": 1.0,
            "diagnostic": "state 'v' became non-finite (-inf)",
        }
    }


@pytest.mark.parametrize("route", ["/api/models/simulate", "/api/characterize", "/api/export/svg"])
def test_catalogue_observation_that_cannot_express_a_firing_rate_is_refused(
    client: TestClient, route: str
) -> None:
    """An actual seeded event cannot publish an infinite rate in either consumer."""
    request = {
        "name": "PoissonNeuron",
        "seed": 1,
        "current": 5e307,
        "duration": 1e-306,
        "dt": 1e-306,
    }
    response = client.post(route, json=request)
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "PoissonNeuron",
        "field": "duration",
        "reason": "the observation interval is too short for a finite firing rate",
    }


@pytest.mark.parametrize(
    "route", ["/api/models/simulate", "/api/export/replay-pack", "/api/export/replay-notebook"]
)
def test_integer_drive_refuses_an_inexact_json_token(client: TestClient, route: str) -> None:
    """Refuse an exact integer before a rounded drive can enter simulation or export."""
    from sc_neurocore.studio.api.schemas import ModelSimulateRequest

    current = 2**53 + 1
    body = {"name": "IntegerQIFNeuron", "current": current, "duration": 1.0}
    serialized = ModelSimulateRequest.model_validate(body).model_dump(mode="json")
    assert serialized["current"] == current
    if route.startswith("/api/export/"):
        body["mode"] = "model"
    response = client.post(route, json=body)
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "IntegerQIFNeuron",
        "field": "current",
        "reason": "integer drive value cannot be represented exactly in float64",
    }


def test_integer_drive_refusal_precedes_durable_job_admission(tmp_path: Path) -> None:
    """Use the real scheduler and verify no simulation receipt is created."""
    from sc_neurocore.studio.platform import StudioRuntimeSettings

    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as http:
        result = http.post(
            "/api/analysis/jobs",
            json={
                "analysis": "simulate",
                "payload": {"name": "IntegerQIFNeuron", "current": 2**53 + 1, "duration": 1.0},
            },
        )
        assert result.status_code == 422, result.text
        assert result.json()["detail"] == {
            "error": "invalid_analysis_payload",
            "model": "IntegerQIFNeuron",
            "field": "current",
            "reason": "integer drive value cannot be represented exactly in float64",
        }
        assert not app.state.studio_job_manager.list_records()


def test_valid_integer_drive_matches_the_model_and_preserves_replay_identity(
    client: TestClient,
) -> None:
    """Preserve the exact boundary input and the existing digest for equal numeric drives."""
    from sc_neurocore.neurons.models.iqif import IntegerQIFNeuron

    current = 2**31 - 1
    native = IntegerQIFNeuron()
    event = native.step(current)
    request = {"name": "IntegerQIFNeuron", "current": current, "duration": 1.0}
    as_int = client.post("/api/models/simulate", json=request)
    as_float = client.post("/api/models/simulate", json={**request, "current": float(current)})
    assert as_int.status_code == as_float.status_code == 200
    observed = as_int.json()
    assert observed["raw"]["drive"] == [current]
    assert observed["raw"]["spike_indices"] == ([0] if event else [])
    assert observed["final_state"] == {"v": float(native.v)}
    assert observed["experiment"] == as_float.json()["experiment"]
    exported = client.post("/api/export/replay-pack", json={**request, "mode": "model"})
    assert exported.status_code == 200, exported.text
    pack = exported.json()
    assert isinstance(pack["request"]["current"], int)
    assert pack["request"]["current"] == current
    assert replay_pack(pack)["verdict"] == "match"


def test_equation_observation_with_underflowing_seconds_does_not_claim_silence(
    client: TestClient,
) -> None:
    """A real event at a subnormal timestep cannot be reported as a zero rate."""
    response = client.post(
        "/api/simulate",
        json={
            "equations": ["dv/dt = 0*v"],
            "init": {"v": 1.0},
            "threshold": "v > 0.5",
            "reset": "v = 0",
            "duration": 1e-322,
            "dt": 1e-322,
        },
    )
    assert response.status_code == 422, response.text
    assert response.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "ode",
        "field": "duration",
        "reason": "the observation interval is too short for a finite firing rate",
    }


@pytest.mark.parametrize("route", ["/api/graph/simulate", "/api/graph/notebook"])
def test_graph_execution_fault_is_an_authored_refusal(client: TestClient, route: str) -> None:
    """Actual finite AdEx inputs overflow during graph execution, never in validation."""
    population = create_population(
        model="AdExNeuron",
        count=1,
        params={"c_m": 1e-300},
        drive={"kind": "constant", "current": 1e300},
    )
    population["id"] = "a"
    response = client.post(
        route, json={"populations": [population], "projections": [], "duration": 1.0, "dt": 0.1}
    )
    assert response.status_code == 422
    assert response.json() == {
        "detail": {
            "error": "graph_execution_failed",
            "reason": "graph execution could not produce a finite result",
        }
    }


@pytest.mark.parametrize("route", ["/api/models/simulate", "/api/export/svg"])
@pytest.mark.parametrize("seed", [None, 9007199254740993, 9223372036854775807])
def test_existing_model_rule_arrives_verbatim(
    client: TestClient, route: str, seed: int | None
) -> None:
    """Deliberate parameter validation retains the original public rule."""
    model = "AdaptiveThresholdIFNeuron" if seed is None else "PoissonNeuron"
    response = client.post(
        route, json={"model_name": model, "params": {"dt": 0.1} if seed is None else {"seed": seed}}
    )
    assert response.status_code == 422
    detail = response.json()["detail"]
    if seed is None:
        assert detail["field"] == "params.dt"
        assert (
            detail["reason"] == "the timestep is set through the dt field, not a parameter override"
        )
    else:
        assert detail["error"] == "experiment_rejected"
        assert detail["field"] == "seed"
        assert detail["reason"] == f"PoissonNeuron accepts a seed in [0, 65535]; received {seed}"


def test_a_step_without_a_signature_has_an_authored_http_reason(tmp_path: Path) -> None:
    """Refuse a step whose signature Python cannot read, without the words of the interpreter.

    The installation's own copy of the model binds a compiled method that
    publishes no signature.
    """
    module = "neurons/models/adaptive_threshold_if.py"
    source = linked_installation(
        tmp_path / "installation", real_files=["neurons/model_catalogue.py", module, *_RUN_CONTRACT]
    )
    with (source / "sc_neurocore" / module).open("a", encoding="utf-8") as model:
        model.write("\nAdaptiveThresholdIFNeuron.step = dict.update\n")

    answer = _simulate_in_installation(
        source,
        tmp_path / "storage",
        {"model_name": "AdaptiveThresholdIFNeuron", "duration": 1.0},
    )

    assert answer["status"] == 422, answer
    assert answer["body"] == {
        "detail": {
            "error": "invalid_model_input",
            "model": "AdaptiveThresholdIFNeuron",
            "field": "step",
            "reason": "model step signature is unavailable",
        }
    }


@pytest.mark.parametrize("dt", [0.25, 1.0, 2.0])
def test_profile_timebase_matches_direct_poisson_dynamics(client: TestClient, dt: float) -> None:
    """Bind the declared bin width and check every event/state and observation time."""
    from sc_neurocore.neurons.models.poisson import PoissonNeuron

    response = client.post(
        "/api/models/simulate",
        json={"model_name": "PoissonNeuron", "dt": dt, "duration": 20, "current": 100, "seed": 123},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    reference = PoissonNeuron(dt_ms=dt, seed=123)
    states: list[int] = []
    spikes: list[int] = []
    for index in range(result["n_steps"]):
        if reference.step(100):
            spikes.append(index)
        states.append(reference.rng_state)
    assert result["dt"] == dt
    assert result["n_steps"] == int(20 / dt)
    assert result["time"] == [(i + 1) * dt for i in range(result["n_steps"])]
    assert result["raw"]["states"]["rng_state"] == states
    assert result["raw"]["spike_indices"] == spikes
    assert result["effective_inputs"]["parameters"]["dt_ms"] == dt
    assert result["final_state"]["rng_state"] == reference.rng_state


@pytest.mark.parametrize("run_dt", [None, 0.5])
def test_legacy_timebase_override_resolves_one_clock(
    client: TestClient, run_dt: float | None
) -> None:
    """A legacy alias alone or matching the run timestep defines one effective clock."""
    body: dict[str, object] = {
        "model_name": "PoissonNeuron",
        "params": {"dt_ms": 0.5},
        "duration": 20,
        "seed": 123,
    }
    if run_dt is not None:
        body["dt"] = run_dt
    response = client.post("/api/models/simulate", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["dt"] == 0.5
    assert response.json()["n_steps"] == 40


def test_conflicting_constructor_timebase_is_refused(client: TestClient) -> None:
    """Never run a Poisson bin width on a contradictory observation clock."""
    response = client.post(
        "/api/models/simulate",
        json={"model_name": "PoissonNeuron", "params": {"dt_ms": 0.5}, "dt": 1.0},
    )
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "error": "invalid_model_input",
        "model": "PoissonNeuron",
        "field": "params.dt_ms",
        "reason": "timebase parameter contradicts the run dt field",
    }


def test_non_millisecond_profile_is_refused_before_execution(tmp_path: Path) -> None:
    """A real profile resource with incompatible units cannot mislabel the run clock.

    The installation's own copy of the Poisson schema declares its clock in
    seconds.
    """
    source, _descriptor = installation_with_descriptors(
        tmp_path / "installation",
        "PoissonNeuron",
        real_files=_RUN_CONTRACT,
        copied=("neurons/model_schemas",),
    )
    schema = source / "sc_neurocore" / "neurons" / "model_schemas" / "poisson.toml"
    text = schema.read_text(encoding="utf-8")
    changed = text.replace('time_unit = "ms"', 'time_unit = "s"').replace(
        'dt_ms = "ms"', 'dt_ms = "s"'
    )
    assert changed != text
    schema.write_text(changed, encoding="utf-8")

    answer = _simulate_in_installation(
        source, tmp_path / "storage", {"model_name": "PoissonNeuron", "dt": 1.0}
    )

    assert answer["status"] == 422
    assert answer["body"]["detail"]["field"] == "dt"
    assert answer["body"]["detail"]["reason"] == (
        "model does not declare one constructor timebase in milliseconds"
    )


@pytest.mark.parametrize(
    ("model", "constructor_dt", "own_binding"),
    [
        pytest.param("AdExNeuron", True, True, id="constructor-dt-macro-step-check"),
        pytest.param("ChialvoMapNeuron", False, False, id="implicit-binding-timebase-check"),
        pytest.param("IntegerQIFNeuron", False, True, id="own-binding-both-checks"),
    ],
)
def test_missing_profile_refuses_an_unverifiable_clock(
    tmp_path: Path, model: str, constructor_dt: bool, own_binding: bool
) -> None:
    """A missing canonical clock resource is refused rather than defaulted.

    The installation ships no model schemas at all. Two defences refuse a
    missing profile, and each case reaches a different set of them:

    - a model with a constructor ``dt`` reaches only the macro-step check,
      because the timebase check accepts ``dt`` before it reads a profile;
    - a model without one whose schema binding is implicit reaches only the
      timebase check, because the macro-step check reads a lost implicit
      schema as no macro step;
    - a model without one that owns its schema binding reaches both.

    The premise of each case is asserted from the checkout first, so a
    catalogue change that moves a model to another group fails here rather
    than letting the case pass through the other defence.
    """
    module = importlib.import_module(f"sc_neurocore.neurons.models.{MODEL_MODULES[model]}")
    cls = getattr(module, model)
    assert ("dt" in model_parameter_contracts(cls).overridable) is constructor_dt
    assert (class_for_schema(schema_for_class(model)) == model) is own_binding
    source = linked_installation(
        tmp_path / "installation",
        real_files=["neurons/model_catalogue.py", *_RUN_CONTRACT],
        withheld=["neurons/model_schemas"],
    )
    assert not (source / "sc_neurocore" / "neurons" / "model_schemas").exists()

    answer = _simulate_in_installation(
        source,
        tmp_path / "storage",
        {"model_name": model, "dt": 1.0, "duration": 10, "current": 10},
    )

    assert answer["status"] == 422, answer
    assert answer["body"]["detail"]["field"] == "dt"
    assert answer["body"]["detail"]["reason"] == "model timestep profile is unavailable or invalid"
