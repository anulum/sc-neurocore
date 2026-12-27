# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training divergence tests

"""A training run whose network leaves the range of its numbers fails and says why."""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from starlette.testclient import TestClient

torch = pytest.importorskip("torch")
from sc_neurocore.conversion.checkpoint_network import build_qcfs_classifier
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.training_weights import TRAINING_WEIGHT_ARTIFACT_PATH
from sc_neurocore.studio.training_convergence import require_converging_network
from sc_neurocore.studio.training_contract import (
    LARGEST_LEARNING_RATE,
    TrainingConfigError,
    resolve_training_config,
)
from sc_neurocore.studio.training_refusals import (
    TRAINING_THRESHOLD_DIVERGED,
    TRAINING_WEIGHT_DIVERGED,
    TrainingRefusal,
)
from sc_neurocore.training import SpikingNet

from tools.host_limits import time_limit

_RUN = {"dataset": "synthetic", "epochs": 3, "batch_size": 32, "timesteps": 4, "hidden": [8]}


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    """Run the Studio with a job folder of its own."""
    root: Path = tmp_path_factory.mktemp("divergence")
    settings = StudioRuntimeSettings(
        job_root_path=str(root / "jobs"),
        audit_log_path=str(root / "audit.jsonl"),
        job_default_timeout_seconds=time_limit(900),
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as running:
        yield running


def _status_at_the_end(client: TestClient, config: dict[str, object]) -> dict[str, object]:
    """Start a run and return its public status once it has ended."""
    started = client.post("/api/training/start", json={**_RUN, **config})
    assert started.status_code == 200, started.text
    deadline = time.monotonic() + time_limit(300.0)
    while time.monotonic() < deadline:
        status = client.get(f"/api/training/status/{started.json()['job_id']}").json()
        assert isinstance(status, dict)
        if status["status"] in {"completed", "failed", "stopped"}:
            return status
        time.sleep(0.1)
    pytest.fail("the run did not end")


def _has_weights(client: TestClient, status: dict[str, object]) -> bool:
    """Tell whether the run left a file of trained weights."""
    path = f"/api/studio/jobs/{status['job_id']}/artifacts/{TRAINING_WEIGHT_ARTIFACT_PATH}"
    return client.get(path).status_code == 200


def _network() -> SpikingNet:
    return SpikingNet(n_input=3, n_hidden=4, n_output=2, learn_threshold=True)


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ({"lr": 50.0, "learn_threshold": True}, TRAINING_THRESHOLD_DIVERGED),
        ({"lr": 0.5, "model_kind": "qcfs_conversion"}, TRAINING_THRESHOLD_DIVERGED),
        ({"lr": LARGEST_LEARNING_RATE, "model_kind": "qcfs_conversion"}, TRAINING_WEIGHT_DIVERGED),
    ],
)
def test_a_diverging_run_fails_with_its_reason(
    client: TestClient, config: dict[str, object], reason: str
) -> None:
    """The caller reads what happened and what to change, and gets no metrics or weights."""
    status = _status_at_the_end(client, config)
    assert (status["status"], status["error"]) == ("failed", reason)
    assert "Start again with a lower learning rate." in reason
    assert status["final_metrics"] is None
    assert not _has_weights(client, status)


def test_a_run_that_converges_ends_as_before(client: TestClient) -> None:
    """A rate that suits the network trains thresholds without a refusal."""
    status = _status_at_the_end(client, {"lr": 0.01, "learn_threshold": True})
    assert (status["status"], status["error"]) == ("completed", None)
    assert status["final_metrics"]
    assert _has_weights(client, status)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_one_weight_that_is_not_finite_is_enough(value: float) -> None:
    """The refusal looks at every value of every parameter."""
    network = _network()
    require_converging_network(network)
    with torch.no_grad():
        [layer for layer in network.modules() if isinstance(layer, torch.nn.Linear)][-1].weight[
            0, -1
        ] = value
    with pytest.raises(TrainingRefusal) as refused:
        require_converging_network(network)
    assert str(refused.value) == TRAINING_WEIGHT_DIVERGED


@pytest.mark.parametrize("logarithm", [100.0, -200.0])
def test_a_learned_threshold_stays_in_the_range_of_its_cell(logarithm: float) -> None:
    """A logarithm can be finite while its threshold is infinite or zero in 32 bits."""
    network = _network()
    with torch.no_grad():
        dict(network.named_parameters())["lifs.0._threshold_log"].fill_(logarithm)
    with pytest.raises(TrainingRefusal) as refused:
        require_converging_network(network)
    assert str(refused.value) == TRAINING_THRESHOLD_DIVERGED


@pytest.mark.parametrize("threshold", [0.0, -0.1])
def test_a_threshold_of_the_source_network_is_above_zero(threshold: float) -> None:
    """The activation of the source network divides by its threshold."""
    network = build_qcfs_classifier(3, (4,), 2, 4)
    require_converging_network(network)
    (name,) = [name for name, _ in network.named_parameters() if name.endswith("theta")]
    with torch.no_grad():
        dict(network.named_parameters())[name].fill_(threshold)
    with pytest.raises(TrainingRefusal) as refused:
        require_converging_network(network)
    assert str(refused.value) == TRAINING_THRESHOLD_DIVERGED


def test_the_largest_rate_is_the_largest_step_of_the_optimiser() -> None:
    """The first step is ten times the rate: the limit still fits 32 bits, one per cent more not."""
    weight = torch.nn.Parameter(torch.zeros(1))
    weight.grad = torch.ones(1)
    torch.optim.Adam([weight], lr=LARGEST_LEARNING_RATE).step()
    assert torch.isfinite(weight).all()
    with pytest.raises(RuntimeError, match="without overflow"):
        torch.optim.Adam([weight], lr=1.01 * LARGEST_LEARNING_RATE).step()


def test_a_rate_no_run_can_start_with_is_refused_before_the_job(client: TestClient) -> None:
    """The refusal names the field and the largest rate, and no job is made."""
    assert resolve_training_config({"lr": LARGEST_LEARNING_RATE}).learning_rate == 3.4e37
    reason = "must be at most 3.4e+37; no 32-bit weight can hold a larger step."
    with pytest.raises(TrainingConfigError) as refused:
        resolve_training_config({"lr": math.nextafter(LARGEST_LEARNING_RATE, math.inf)})
    assert (refused.value.field, refused.value.reason) == ("lr", reason)
    before = client.get("/api/training/jobs").json()
    response = client.post("/api/training/start", json={**_RUN, "lr": 1e38})
    assert response.status_code == 422
    assert (response.json()["detail"]["field"], response.json()["detail"]["reason"]) == (
        "lr",
        reason,
    )
    assert client.get("/api/training/jobs").json() == before
