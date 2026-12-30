# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training weight-attach failure contracts

"""Exercise public warm and live attach failures through real job storage."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    write_training_weight_checkpoint,
)
from sc_neurocore.studio.platform.training_weights import (
    TRAINING_WEIGHT_ARTIFACT_PATH,
    TRAINING_WEIGHT_METADATA_ARTIFACT_PATH,
    TRAINING_WEIGHT_RESTORE_ATTACH_EVIDENCE_ARTIFACT_PATH,
    training_architecture_fingerprint,
)
from sc_neurocore.studio.training import TRAINING_EVENT_LOG_ARTIFACT_PATH
from tools.host_limits import time_limit

_SOURCE_CONFIG = {"dataset": "synthetic", "hidden": [16]}


def _build_client(tmp_path: Path, *, job_timeout_seconds: float | None = None) -> TestClient:
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
        job_default_timeout_seconds=time_limit(120)
        if job_timeout_seconds is None
        else job_timeout_seconds,
    )
    return TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )


def _manager(client: TestClient) -> StudioJobManager:
    application = cast(Any, client.app)
    return cast(StudioJobManager, application.state.studio_job_manager)


def _weights_bytes() -> bytes:
    torch = pytest.importorskip("torch")
    from sc_neurocore.training import SpikingNet

    model = SpikingNet(n_input=64, n_hidden=16, n_output=10, n_layers=1)
    buffer = io.BytesIO()
    torch.save(
        {
            "config": dict(_SOURCE_CONFIG),
            "final_metrics": {"val_accuracy": 0.5},
            "model_info": {"architecture": "64->16->10"},
            "model_state_dict": model.state_dict(),
            "schema_version": "studio.training.torch-state-dict.v1",
        },
        buffer,
    )
    return buffer.getvalue()


def _parameter_count(weights: bytes) -> int:
    torch = pytest.importorskip("torch")
    checkpoint = torch.load(io.BytesIO(weights), weights_only=True)
    return int(sum(tensor.numel() for tensor in checkpoint["model_state_dict"].values()))


def _detached_summary(tmp_path: Path, weights: bytes) -> dict[str, object]:
    context = StudioJobContext(
        job_id="sj_detached_summary",
        work_dir=tmp_path / "detached-summary",
        cancel_event=threading.Event(),
        max_artifact_bytes=50_000_000,
    )
    return cast(
        dict[str, object],
        write_training_weight_checkpoint(
            context,
            weights_payload=weights,
            config=dict(_SOURCE_CONFIG),
            architecture="64->16->10",
            parameter_count=_parameter_count(weights),
            final_metrics={"val_accuracy": 0.5},
        ).to_public_dict(),
    )


def _submit_source(
    manager: StudioJobManager,
    *,
    weights: bytes,
    publish_artifacts: bool,
    detached_summary: dict[str, object] | None = None,
) -> str:
    def task(context: StudioJobContext) -> dict[str, object]:
        summary = detached_summary
        if publish_artifacts:
            summary = cast(
                dict[str, object],
                write_training_weight_checkpoint(
                    context,
                    weights_payload=weights,
                    config=dict(_SOURCE_CONFIG),
                    architecture="64->16->10",
                    parameter_count=_parameter_count(weights),
                    final_metrics={"val_accuracy": 0.5},
                ).to_public_dict(),
            )
        assert summary is not None
        return {
            "training_status": "completed",
            "final_metrics": {"val_accuracy": 0.5},
            "weight_checkpoint": summary,
        }

    submitted = manager.submit(
        kind="training",
        owner="studio-training",
        request_id=None,
        task=task,
    )
    completed = manager.wait(submitted.job_id, timeout_seconds=time_limit(10.0))
    assert completed.status == "completed"
    return completed.job_id


def _wait_running(manager: StudioJobManager, job_id: str, *, seconds: float | None = None) -> None:
    deadline = time.monotonic() + (time_limit(10) if seconds is None else seconds)
    while manager.record(job_id).status != "running":
        if time.monotonic() >= deadline:
            pytest.fail("target job did not reach running state")
        time.sleep(0.01)


def _process_target(
    manager: StudioJobManager, *, seconds: float = 8.0, kind: str = "training"
) -> str:
    target = manager.submit_process_task(
        kind=kind,
        owner="studio-training",
        request_id=None,
        task_path="tests.studio_job_tasks:process_sleep_task",
        payload={"seconds": seconds},
    )
    _wait_running(manager, target.job_id)
    return target.job_id


def test_warm_attach_distinguishes_missing_and_corrupt_artifacts(tmp_path: Path) -> None:
    """Warm attach maps undeclared and unavailable source artifacts separately."""
    weights = _weights_bytes()
    client = _build_client(tmp_path)
    manager = _manager(client)
    missing_source = _submit_source(
        manager,
        weights=weights,
        publish_artifacts=False,
        detached_summary=_detached_summary(tmp_path, weights),
    )

    missing = client.post(
        "/api/studio/training/weight-restore/attach",
        json={"source_job_id": missing_source, "config": dict(_SOURCE_CONFIG)},
    )

    corrupt_source = _submit_source(manager, weights=weights, publish_artifacts=True)
    metadata_path = tmp_path / "jobs" / corrupt_source / TRAINING_WEIGHT_METADATA_ARTIFACT_PATH
    metadata_path.unlink()
    corrupt = client.post(
        "/api/studio/training/weight-restore/attach",
        json={"source_job_id": corrupt_source, "config": dict(_SOURCE_CONFIG)},
    )

    assert missing.status_code == 404
    assert missing.json()["detail"] == "training_weight_artifact_not_found"
    assert corrupt.status_code == 409
    assert corrupt.json()["detail"] == "training_weight_artifact_unavailable"


def test_live_attach_distinguishes_source_and_artifact_failures(tmp_path: Path) -> None:
    """Live attach returns stable errors for source and artifact failure classes."""
    weights = _weights_bytes()
    client = _build_client(tmp_path)
    manager = _manager(client)
    target_job_id = _process_target(manager)

    missing_source = client.post(
        "/api/studio/training/weight-restore/attach/live",
        json={"target_job_id": target_job_id, "source_job_id": "sj_missing"},
    )

    undeclared_source = _submit_source(
        manager,
        weights=weights,
        publish_artifacts=False,
        detached_summary=_detached_summary(tmp_path, weights),
    )
    undeclared = client.post(
        "/api/studio/training/weight-restore/attach/live",
        json={"target_job_id": target_job_id, "source_job_id": undeclared_source},
    )

    corrupt_source = _submit_source(manager, weights=weights, publish_artifacts=True)
    metadata_path = tmp_path / "jobs" / corrupt_source / TRAINING_WEIGHT_METADATA_ARTIFACT_PATH
    metadata_path.unlink()
    corrupt = client.post(
        "/api/studio/training/weight-restore/attach/live",
        json={"target_job_id": target_job_id, "source_job_id": corrupt_source},
    )
    manager.cancel(target_job_id)
    manager.wait(target_job_id, timeout_seconds=time_limit(10.0))

    assert missing_source.status_code == 404
    assert missing_source.json()["detail"] == "source_job_not_found"
    assert undeclared.status_code == 404
    assert undeclared.json()["detail"] == "training_weight_artifact_not_found"
    assert corrupt.status_code == 409
    assert corrupt.json()["detail"] == "training_weight_artifact_unavailable"


def test_live_attach_leaves_a_running_job_of_another_kind_alone(tmp_path: Path) -> None:
    """A running analysis is no training run, so nothing is delivered into its work directory."""
    client = _build_client(tmp_path)
    manager = _manager(client)
    source = _submit_source(manager, weights=_weights_bytes(), publish_artifacts=True)
    target = _process_target(manager, kind="analysis")

    response = client.post(
        "/api/studio/training/weight-restore/attach/live",
        json={"target_job_id": target, "source_job_id": source},
    )
    status = manager.record(target).status
    delivered = [path.name for path in (tmp_path / "jobs" / target).rglob("*model_state*")]
    manager.cancel(target)
    manager.wait(target, timeout_seconds=time_limit(10.0))

    assert (response.status_code, response.json()["detail"]) == (404, "training_job_not_found")
    assert (status, delivered) == ("running", [])


def test_live_attach_rejects_non_process_target_at_control_delivery(tmp_path: Path) -> None:
    """A running thread target fails closed when process control is unavailable."""
    weights = _weights_bytes()
    client = _build_client(tmp_path)
    manager = _manager(client)
    release = threading.Event()

    def thread_task(_context: StudioJobContext) -> dict[str, object]:
        release.wait(timeout=time_limit(5.0))
        return {}

    target = manager.submit(
        kind="training",
        owner="studio-training",
        request_id=None,
        task=thread_task,
    )
    _wait_running(manager, target.job_id)
    source_job_id = _submit_source(manager, weights=weights, publish_artifacts=True)

    response = client.post(
        "/api/studio/training/weight-restore/attach/live",
        json={"target_job_id": target.job_id, "source_job_id": source_job_id},
    )
    release.set()
    manager.wait(target.job_id, timeout_seconds=time_limit(10.0))

    assert response.status_code == 409
    assert response.json()["detail"] == "training_job_not_running"


def test_live_attach_maps_control_delivery_race_to_conflict(tmp_path: Path) -> None:
    """A target that stops while the request reads the weights gets nothing and is a conflict."""
    client = _build_client(tmp_path)
    manager = _manager(client)
    target_job_id = _process_target(manager)
    source_job_id = _submit_source(manager, weights=_weights_bytes(), publish_artifacts=True)
    running = [target_job_id]
    ended: list[str] = []

    def stop_the_target(event: str, arguments: tuple[object, ...]) -> None:
        """Stop the target once, when the request opens the source's weights."""
        if (
            running
            and event == "open"
            and str(arguments[0]).endswith(TRAINING_WEIGHT_ARTIFACT_PATH)
        ):
            target = running.pop()
            manager.cancel(target)
            ended.append(manager.wait(target, timeout_seconds=time_limit(10.0)).status)

    sys.addaudithook(stop_the_target)
    response = client.post(
        "/api/studio/training/weight-restore/attach/live",
        json={"target_job_id": target_job_id, "source_job_id": source_job_id},
    )
    delivered = [path.name for path in (tmp_path / "jobs" / target_job_id).rglob("*model_state*")]

    assert (response.status_code, response.json()["detail"]) == (409, "training_job_not_running")
    assert (ended, delivered) == (["cancelled"], [])


def test_live_attach_rejects_another_architecture_started_here(tmp_path: Path) -> None:
    """Two runs of this Studio with different network shapes are refused at the route."""
    pytest.importorskip("torch")
    client = _build_client(tmp_path)
    manager = _manager(client)
    source = client.post(
        "/api/training/start",
        json={
            "dataset": "synthetic",
            "hidden": [16],
            "epochs": 1,
            "batch_size": 1024,
            "timesteps": 1,
        },
    )
    source_job_id = cast(str, source.json()["job_id"])
    source_record = manager.wait(source_job_id, timeout_seconds=time_limit(120.0))
    assert source_record.status == "completed"

    target = client.post(
        "/api/training/start",
        json={
            "dataset": "synthetic",
            "hidden": [8],
            "epochs": 100_000,
            "batch_size": 1024,
            "timesteps": 1,
        },
    )
    target_job_id = cast(str, target.json()["job_id"])
    _wait_running(manager, target_job_id)

    response = client.post(
        "/api/studio/training/weight-restore/attach/live",
        json={"target_job_id": target_job_id, "source_job_id": source_job_id},
    )
    manager.cancel(target_job_id)
    manager.wait(target_job_id, timeout_seconds=time_limit(120.0))

    assert response.status_code == 409
    assert response.json()["detail"] == "architecture_incompatible"


#: A second Studio on the same job root, with its own registry of the runs it started. It
#: finishes a source run, starts a long target run and ends the target when told to.
_OTHER_STUDIO = """
import json, sys
from starlette.testclient import TestClient
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings

timeout = float(sys.argv[4])
settings = StudioRuntimeSettings(
    job_root_path=sys.argv[1], audit_log_path=sys.argv[2], job_default_timeout_seconds=timeout
)
headers = {"sec-fetch-site": "none"}
with TestClient(create_app(settings), base_url="http://127.0.0.1", headers=headers) as client:
    manager = client.app.state.studio_job_manager
    for hidden, epochs in ((16, 1), (int(sys.argv[3]), 100_000)):
        config = {"dataset": "synthetic", "hidden": [hidden], "epochs": epochs}
        config |= {"batch_size": 1024, "timesteps": 1}
        job_id = client.post("/api/training/start", json=config).json()["job_id"]
        if epochs == 1:
            assert manager.wait(job_id, timeout_seconds=timeout).status == "completed"
        print(job_id, flush=True)
    sys.stdin.readline()
    manager.cancel(job_id)
    manager.wait(job_id, timeout_seconds=timeout)
"""


@contextmanager
def _runs_of_another_studio(tmp_path: Path, *, target_hidden: int) -> Iterator[tuple[str, str]]:
    """Yield a finished source run and a target run that another Studio process started."""
    timeout = time_limit(120.0)
    arguments = [
        str(tmp_path / "jobs"),
        str(tmp_path / "other.jsonl"),
        str(target_hidden),
        str(timeout),
    ]
    other = subprocess.Popen(
        [sys.executable, "-c", _OTHER_STUDIO, *arguments],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert other.stdout is not None
        source, target = other.stdout.readline().strip(), other.stdout.readline().strip()
        assert source and target
        yield source, target
        other.communicate("stop\n", timeout=timeout)
    finally:
        other.kill()
        other.wait(timeout=time_limit(30.0))


def test_live_attach_rejects_another_architecture_of_runs_started_elsewhere(
    tmp_path: Path,
) -> None:
    """The recorded configurations decide, so a run this process never started is compared too."""
    pytest.importorskip("torch")
    with _runs_of_another_studio(tmp_path, target_hidden=8) as (source, target):
        client = _build_client(tmp_path)
        _wait_running(_manager(client), target)
        response = client.post(
            "/api/studio/training/weight-restore/attach/live",
            json={"target_job_id": target, "source_job_id": source},
        )

    assert (response.status_code, response.json()["detail"]) == (409, "architecture_incompatible")


def test_live_attach_records_the_architecture_of_a_target_started_elsewhere(
    tmp_path: Path,
) -> None:
    """The answer and the worker's evidence name the target's network, not the default one."""
    pytest.importorskip("torch")
    with _runs_of_another_studio(tmp_path, target_hidden=16) as (source, target):
        client = _build_client(tmp_path)
        _wait_running(_manager(client), target)
        response = client.post(
            "/api/studio/training/weight-restore/attach/live",
            json={"target_job_id": target, "source_job_id": source},
        )
        evidence = (
            tmp_path / "jobs" / target / TRAINING_WEIGHT_RESTORE_ATTACH_EVIDENCE_ARTIFACT_PATH
        )
        deadline = time.monotonic() + time_limit(60.0)
        while not evidence.is_file() and time.monotonic() < deadline:
            time.sleep(0.05)
        recorded = json.loads(evidence.read_text(encoding="utf-8"))

    expected = training_architecture_fingerprint(_SOURCE_CONFIG)
    assert expected != training_architecture_fingerprint({})
    assert response.status_code == 200, response.text
    assert response.json()["architecture_fingerprint"] == expected
    assert recorded["architecture_fingerprint"] == expected
    assert (recorded["mode"], recorded["target_job_id"]) == ("live", target)


def _live_training_log(
    manager: StudioJobManager, job_id: str, budget: float
) -> Iterator[tuple[int, dict[str, Any]]]:
    """Yield complete worker records and the byte position just after each line."""
    deadline = time.monotonic() + budget
    offset = consumed = 0
    tail = b""
    while time.monotonic() < deadline:
        part, offset = manager.read_live_artifact_bytes(
            job_id, TRAINING_EVENT_LOG_ARTIFACT_PATH, offset=offset
        )
        if not part:
            time.sleep(0.05)
            continue
        *lines, tail = (tail + part).split(b"\n")
        for line in lines:
            consumed += len(line) + 1
            yield consumed, json.loads(line)
    pytest.fail(f"training {job_id} stalled after {consumed} complete bytes")


@pytest.mark.parametrize(
    ("batch_size", "timesteps", "minimum_bytes"),
    [(64, 25, 0), (1024, 1, 64 * 1024)],
    ids=["several-batches", "across-log-reads"],
)
def test_a_run_tells_its_readers_what_it_did_with_weights_it_was_given(
    tmp_path: Path, batch_size: int, timesteps: int, minimum_bytes: int
) -> None:
    """Replay both weight decisions and every intervening epoch after cancellation."""
    budget = time_limit(300)
    config = {**_SOURCE_CONFIG, "batch_size": batch_size, "timesteps": timesteps}
    with _build_client(tmp_path, job_timeout_seconds=3 * budget) as client:
        manager = _manager(client)
        started = client.post("/api/training/start", json={**config, "epochs": 1})
        assert started.status_code == 200, started.text
        source = cast(str, started.json()["job_id"])
        assert manager.wait(source, timeout_seconds=budget).status == "completed"
        started = client.post("/api/training/start", json={**config, "epochs": 100_000})
        assert started.status_code == 200, started.text
        target = cast(str, started.json()["job_id"])
        _wait_running(manager, target, seconds=budget)

        records = _live_training_log(manager, target, budget)
        logged: list[dict[str, Any]] = []

        def read_through(kind: str, at_least: int = 0) -> None:
            """Wait for a complete event of the requested kind beyond a byte count."""
            while True:
                position, event = next(records)
                logged.append(event)
                if event["event"] == kind and position >= at_least:
                    return

        given = client.post(
            "/api/studio/training/weight-restore/attach/live",
            json={"target_job_id": target, "source_job_id": source},
        )
        assert given.status_code == 200, given.text
        # On the fast run place the refusal beyond the first 64 KiB of real epochs.
        read_through("attach")
        read_through("epoch", minimum_bytes)
        manager.send_control_command(target, command={"action": "attach_weights"})
        read_through("attach_rejected")
        # A cancellation within an epoch may leave no record of that epoch.
        read_through("epoch")
        manager.cancel(target)
        assert manager.wait(target, timeout_seconds=budget).status == "cancelled"

        response = client.get(f"/api/training/stream/{target}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = response.text.split("\n\n")
    events = [json.loads(frame.removeprefix("data: ")) for frame in frames if frame]
    assert events[-1]["event"] == "stopped"
    # The worker can finish more epochs between the last live read and cancellation.
    # Only complete lines are published. The manager supplies the final stop frame.
    log_path = tmp_path / "jobs" / target / TRAINING_EVENT_LOG_ARTIFACT_PATH
    with log_path.open("rb") as stream:
        history = [json.loads(line) for line in stream if line.endswith(b"\n")]
    assert history[: len(logged)] == logged
    if history[-1]["event"] == "stopped":
        history.pop()
    assert events[:-1] == history
    epochs = [event["data"]["epoch"] for event in history if event["event"] == "epoch"]
    assert epochs == list(range(len(epochs)))
    said = [at for at, event in enumerate(events) if event["event"].startswith("attach")]
    taken, refused = (events[at] for at in said)
    assert (taken["event"], taken["data"]["mode"]) == ("attach", "live")
    assert (refused["event"], refused["data"]["reason"]) == ("attach_rejected", "invalid_command")
    for at in said:
        assert events[at + 1]["event"] == "epoch"
        assert events[at + 1]["data"]["epoch"] == events[at]["data"]["epoch"]
