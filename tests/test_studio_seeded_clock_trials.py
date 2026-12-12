# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio reproducibility for models with NumPy seed support

"""Exercise stochastic model clocks and replay through Studio and native neurons."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from sc_neurocore.neurons.models.huber_braun import HuberBraunNeuron
from sc_neurocore.neurons.models.stochastic_if import StochasticIFNeuron
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.experiment_spec import (
    ExperimentRejected,
    resolve_model_experiment,
    run_experiment,
)
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.replay_pack import build_replay_pack, replay_pack

_MODELS = (HuberBraunNeuron, StochasticIFNeuron)
_MAX_SEED = 2**63 - 1


@pytest.mark.parametrize("model", _MODELS)
@pytest.mark.parametrize("seed", [0, 2**53 + 1, _MAX_SEED])
def test_exact_seed_reproduces_native_states_and_sealed_trials(
    model: type[HuberBraunNeuron] | type[StochasticIFNeuron], seed: int
) -> None:
    """Match every step against a separately seeded native neuron and replay the pack."""
    request = {"name": model.__name__, "dt": 0.1, "duration": 0.3, "current": 2.0}
    spec = resolve_model_experiment({**request, "seed": seed})
    assert spec.cacheable
    assert spec.public["randomness"]["seed"] == seed
    assert spec.public["parameters"]["seed"] == seed
    result = run_experiment(spec)
    reference = model(dt=0.1, seed=seed)
    assert result["initial_state"]["v"] == reference.v
    voltages = []
    for _ in range(3):
        reference.step(2.0)
        voltages.append(reference.v)
    assert result["raw"]["states"]["v"] == voltages
    assert result["final_state"]["v"] == reference.v
    assert run_experiment(spec)["raw"] == result["raw"]

    # A project with a constructor seed must seal one exact integer in its replay request.
    pack = build_replay_pack({**request, "params": {"seed": seed}})
    saved = json.loads(json.dumps(pack, allow_nan=False))
    assert saved["request"]["seed"] == seed
    assert "seed" not in saved["request"].get("params", {})
    assert saved["experiment_sha256"] == spec.experiment_sha256
    assert replay_pack(saved, tolerance=0.0)["verdict"] == "match"


@pytest.mark.parametrize("model", _MODELS)
@pytest.mark.parametrize("seed", [-1, _MAX_SEED + 1])
def test_seed_outside_the_generator_domain_is_refused_before_execution(
    model: type[HuberBraunNeuron] | type[StochasticIFNeuron], seed: int
) -> None:
    """Both supported seed locations must name the offending value and legal range."""
    for fields in ({"seed": seed}, {"params": {"seed": seed}}):
        with pytest.raises(ExperimentRejected) as error:
            resolve_model_experiment({"name": model.__name__, **fields})
        assert error.value.field == "seed"
        assert (
            error.value.reason
            == f"{model.__name__} accepts a seed in [0, {_MAX_SEED}]; received {seed}"
        )


@pytest.mark.parametrize("model", _MODELS)
def test_fresh_http_trial_can_be_reproduced_only_with_a_recorded_seed(
    tmp_path: Path, model: type[HuberBraunNeuron] | type[StochasticIFNeuron]
) -> None:
    """Refuse unseeded replay and verify the draw returned by a real fresh run."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    route = "/api/models/simulate"
    body = {"model_name": model.__name__, "dt": 0.1, "duration": 0.3}
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        refused = client.post(route, json={**body, "trial": "replay"})
        assert refused.status_code == 422, refused.text
        assert refused.json()["detail"]["field"] == "seed"
        response = client.post(route, json={**body, "trial": "fresh"})
        assert response.status_code == 200, response.text
        fresh = response.json()
        random = fresh["experiment"]["randomness"]
        assert random["kind"] == "seeded-model"
        assert random["seed_source"] == "drawn"
        seed = random["seed"]
        assert type(seed) is int and 0 <= seed <= _MAX_SEED
        assert not fresh["experiment"]["cache"]["cacheable"]
        assert not fresh["cache"]["hit"]
        replay = client.post(route, json={**body, "trial": "replay", "seed": seed})
        assert replay.status_code == 200, replay.text
        repeated = replay.json()
        assert repeated["experiment"]["randomness"]["seed_source"] == "request"
        assert repeated["experiment"]["parameters"]["seed"] == seed
        assert repeated["raw"] == fresh["raw"]
        assert repeated["final_state"] == fresh["final_state"]


@pytest.mark.parametrize("model", _MODELS)
def test_adjacent_large_seeds_remain_distinct_in_the_http_cache(
    tmp_path: Path, model: type[HuberBraunNeuron] | type[StochasticIFNeuron]
) -> None:
    """Two integers indistinguishable as doubles must never share a cached trial."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    body = {"model_name": model.__name__, "dt": 0.1, "duration": 0.3}
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        route = "/api/models/simulate"
        first = client.post(route, json={**body, "seed": _MAX_SEED})
        other = client.post(route, json={**body, "params": {"seed": _MAX_SEED - 1}})
        again = client.post(route, json={**body, "seed": _MAX_SEED})
        assert first.status_code == 200, first.text
        assert other.status_code == 200, other.text
        assert again.status_code == 200, again.text
        original = first.json()
        adjacent = other.json()
        assert original["experiment"]["randomness"]["seed"] == _MAX_SEED
        assert adjacent["experiment"]["randomness"]["seed"] == _MAX_SEED - 1
        assert original["cache"]["key"] != adjacent["cache"]["key"]
        assert original["raw"]["states"]["v"] != adjacent["raw"]["states"]["v"]
        assert again.json()["cache"]["hit"] is True
        assert again.json()["raw"] == original["raw"]
