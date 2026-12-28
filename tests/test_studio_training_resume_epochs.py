# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests of how many epochs a continued training run may ask for

"""Continue a stored run of two epochs for one, two and three epochs in total.

A continuation counts the epochs already done, so a total of one or two leaves none to
train. The service refuses it before a job starts, and the worker refuses it again when a
job reaches it without that answer. A warm start counts its own epochs.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, cast

import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    StudioJobManager,
    StudioRuntimeSettings,
    build_training_weight_restore_plan,
    training_architecture_fingerprint,
)
from sc_neurocore.studio.platform.jobs_models import StudioJobRecord
from sc_neurocore.studio.platform.training_process import (
    TRAINING_ATTACH_PROCESS_TASK,
    TRAINING_ATTACH_SEED_METADATA_PATH,
    TRAINING_ATTACH_SEED_WEIGHTS_PATH,
    TRAINING_PROCESS_TASK,
)
from sc_neurocore.studio.platform.training_weights import (
    TRAINING_WEIGHT_ARTIFACT_PATH,
    TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
)
from sc_neurocore.studio.training_contract import resolve_training_config
from sc_neurocore.studio.training_refusals import (
    TRAINING_RESUME_FINISHED,
    TRAINING_RESUME_OTHER_SETTINGS,
)

from tools.host_limits import time_limit

pytest.importorskip("torch")

FINISHED = 2
CONFIG: dict[str, Any] = {
    "dataset": "synthetic",
    "epochs": FINISHED,
    "batch_size": 64,
    "hidden": [8],
    "timesteps": 2,
    "seed": 11,
}


class Studio:
    """A real Studio application that holds one finished training run."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        application = cast(FastAPI, client.app)
        self.jobs = cast(StudioJobManager, application.state.studio_job_manager)
        started = client.post("/api/training/start", json=CONFIG)
        assert started.status_code == 200, started.text
        self.source = str(started.json()["job_id"])
        assert self.ended(self.source).status == "completed"

    def ended(self, job_id: str) -> StudioJobRecord:
        """Wait for a job and return its last record."""
        return self.jobs.wait(job_id, timeout_seconds=time_limit(120.0))

    def attach(self, mode: str, epochs: int, source: str | None = None) -> Any:
        """Ask the service for a run that begins with the stored weights."""
        return self.client.post(
            "/api/studio/training/weight-restore/attach",
            json={
                "source_job_id": source or self.source,
                "mode": mode,
                "config": {**CONFIG, "epochs": epochs},
            },
        )

    def trained(self, job_id: str) -> list[int]:
        """Return the epochs that a job reports as trained."""
        log, _ = self.jobs.read_live_artifact_bytes(job_id, "training/events.jsonl", offset=0)
        events = [json.loads(line) for line in log.splitlines()]
        return [event["data"]["epoch"] for event in events if event["event"] == "epoch"]


@pytest.fixture(scope="module")
def studio(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Studio]:
    """Start the application and train the source run once for all tests."""
    folder = tmp_path_factory.mktemp("studio")
    settings = StudioRuntimeSettings(
        job_root_path=str(folder / "jobs"), job_default_timeout_seconds=time_limit(120.0)
    )
    with TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        yield Studio(client)


@pytest.mark.parametrize("epochs", [1, 2])
def test_the_service_refuses_a_resume_without_a_further_epoch(studio: Studio, epochs: int) -> None:
    """Name the smallest total that trains something, and start no job."""
    before = {record.job_id for record in studio.jobs.list_records()}

    answer = studio.attach("exact_resume", epochs)

    assert answer.status_code == 422
    assert answer.json()["detail"] == (
        "epochs: the source run finished 2, so an exact resume needs a total of at least 3."
        " A warm start may train for any number."
    )
    assert {record.job_id for record in studio.jobs.list_records()} == before


def test_one_more_epoch_continues_the_run(studio: Studio) -> None:
    """Train the third epoch alone."""
    answer = studio.attach("exact_resume", 3)

    assert answer.status_code == 200, answer.text
    job_id = answer.json()["job_id"]
    assert studio.ended(job_id).status == "completed"
    assert studio.trained(job_id) == [2]


def test_another_configuration_is_named_to_the_reader_of_the_job(studio: Studio) -> None:
    """The job says why it cannot continue the run, and what is possible in its place."""
    answer = studio.client.post(
        "/api/studio/training/weight-restore/attach",
        json={
            "source_job_id": studio.source,
            "mode": "exact_resume",
            "config": {**CONFIG, "epochs": 3, "lr": 0.5},
        },
    )

    assert answer.status_code == 200, answer.text
    ended = studio.ended(answer.json()["job_id"])
    assert (ended.status, ended.public_error) == ("failed", TRAINING_RESUME_OTHER_SETTINGS)
    status = studio.client.get(f"/api/training/status/{ended.job_id}").json()
    assert status["error"] == TRAINING_RESUME_OTHER_SETTINGS
    assert studio.trained(ended.job_id) == []


@pytest.mark.parametrize("epochs", [1, 2, 3])
def test_a_warm_start_counts_its_own_epochs(studio: Studio, epochs: int) -> None:
    """Begin at the first epoch, however many the stored run has behind it."""
    answer = studio.attach("warm_start", epochs)

    assert answer.status_code == 200, answer.text
    job_id = answer.json()["job_id"]
    assert studio.ended(job_id).status == "completed"
    assert studio.trained(job_id) == list(range(epochs))


@pytest.mark.parametrize("epochs", [1, 2, 3])
def test_the_worker_judges_the_stored_position_itself(studio: Studio, epochs: int) -> None:
    """Give the worker the payload that the service would withhold, and read its answer."""
    config = dict(resolve_training_config({**CONFIG, "epochs": epochs}).to_public_dict())
    status = studio.client.get(f"/api/training/status/{studio.source}").json()
    plan = build_training_weight_restore_plan(
        source_job_id=studio.source,
        source_status=status["status"],
        weight_checkpoint=status["weight_checkpoint"],
    )
    seeds = {
        TRAINING_ATTACH_SEED_WEIGHTS_PATH: TRAINING_WEIGHT_ARTIFACT_PATH,
        TRAINING_ATTACH_SEED_METADATA_PATH: TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
    }

    submitted = studio.jobs.submit_process_task(
        kind="training",
        owner="studio-training",
        request_id=None,
        task_path=TRAINING_ATTACH_PROCESS_TASK,
        training_config=config,
        payload={
            "config": config,
            "restore_plan": plan.to_public_dict(),
            "architecture_fingerprint": training_architecture_fingerprint(config),
            "mode": "exact_resume",
        },
        seed_inputs={
            seed: studio.jobs.read_artifact(studio.source, path).payload
            for seed, path in seeds.items()
        },
    )

    ended = studio.ended(submitted.job_id)
    if epochs > FINISHED:
        assert ended.status == "completed"
        assert studio.trained(ended.job_id) == [2]
    else:
        assert (ended.status, ended.public_error) == ("failed", TRAINING_RESUME_FINISHED)
        assert studio.client.get(f"/api/training/status/{ended.job_id}").json()["error"] == (
            TRAINING_RESUME_FINISHED
        )


def test_a_source_without_a_stored_configuration_is_judged_by_the_worker(studio: Studio) -> None:
    """The service cannot know the epochs of such a job, but its weights carry them."""
    config = dict(resolve_training_config(CONFIG).to_public_dict())
    source = studio.jobs.submit_process_task(
        kind="training",
        owner="studio-training",
        request_id=None,
        task_path=TRAINING_PROCESS_TASK,
        payload=config,
    )
    ended = studio.ended(source.job_id)
    assert (ended.status, ended.training_config) == ("completed", None)

    answer = studio.attach("exact_resume", FINISHED, source.job_id)

    assert answer.status_code == 200, answer.text
    resumed = studio.ended(answer.json()["job_id"])
    assert (resumed.status, resumed.public_error) == ("failed", TRAINING_RESUME_FINISHED)
