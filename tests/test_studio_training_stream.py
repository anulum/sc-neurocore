# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — durable Training Monitor stream tests

"""Exercise the public Training Monitor stream after process-local proxy loss."""

from __future__ import annotations

import json
import hashlib
import queue
import threading
import time
import tracemalloc
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import cast

import pytest
from fastapi.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform.jobs import (
    StudioJobArtifactUnavailable,
    StudioJobContext,
    StudioJobManager,
)
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.training import (
    TRAINING_EVENT_LOG_ARTIFACT_PATH,
    TrainingJob,
    get_training_status,
    stream_metrics,
)
from tools.host_limits import this_host, time_limit

# The most that one read of a live artefact returns when the caller names no size.
_SLICE = 64 * 1024


def _event(frame: str) -> dict[str, object]:
    """Decode one SSE frame received from the public training facade."""
    return cast(dict[str, object], json.loads(frame.removeprefix("data: ").strip()))


def test_unregistered_live_training_stream_keeps_tail_and_terminal(tmp_path: Path) -> None:
    """A second API process can tail its durable job until real completion."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"training"}),
        default_timeout_seconds=time_limit(60.0),
    )
    release = threading.Event()

    def task(context: StudioJobContext) -> dict[str, object]:
        """Record the last epoch and publish the worker timestamp on release."""
        context.append_artifact_event(
            "training/events.jsonl",
            {"event": "epoch", "data": {"epoch": 1}, "timestamp": 1.0},
        )
        assert release.wait(timeout=time_limit(30.0))
        context.append_artifact_event(
            "training/events.jsonl",
            {"event": "completed", "data": {"train_accuracy": 0.75}, "timestamp": 2.0},
        )
        return {"final_metrics": {"train_accuracy": 0.75}}

    record = manager.submit(kind="training", owner="studio-training", request_id=None, task=task)
    deadline = time.monotonic() + time_limit(30.0)
    while True:
        payload, _ = manager.read_live_artifact_bytes(
            record.job_id, "training/events.jsonl", offset=0
        )
        if payload:
            break
        if time.monotonic() >= deadline:
            raise AssertionError("training worker did not publish an epoch")
        time.sleep(0.01)

    stream = stream_metrics(record.job_id, manager)
    try:
        assert _event(next(stream)) == {
            "event": "epoch",
            "data": {"epoch": 1},
            "timestamp": 1.0,
        }
        assert _event(next(stream)) == {"event": "heartbeat"}
        release.set()
        assert manager.wait(record.job_id, timeout_seconds=time_limit(30.0)).status == "completed"
        terminal = _event(next(stream))
        assert terminal["event"] == "completed"
        assert terminal["data"] == {"train_accuracy": 0.75}
        assert terminal["timestamp"] == 2.0
        assert list(stream) == []
    finally:
        release.set()
        stream.close()


def test_training_status_and_stream_refuse_other_job_kind(tmp_path: Path) -> None:
    """Training routes do not expose a persisted evidence job as training."""
    manager = StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"training", "evidence"}),
        default_timeout_seconds=time_limit(60.0),
    )
    record = manager.submit(
        kind="evidence", owner="studio-evidence", request_id=None, task=lambda _context: {}
    )
    assert manager.wait(record.job_id, timeout_seconds=time_limit(30.0)).status == "completed"
    assert get_training_status(record.job_id, manager) == {
        "error": f"Job {record.job_id} not found"
    }
    assert [_event(frame) for frame in stream_metrics(record.job_id, manager)] == [
        {"event": "error", "data": {"message": "Job not found"}}
    ]


def test_restarted_interrupted_training_stream_keeps_recovery_verdict(tmp_path: Path) -> None:
    """An interrupted durable training job never becomes a failed run in SSE."""
    root = tmp_path / "jobs"
    ledger = StudioJobLedger(root=root)
    created = ledger.create(
        job_id="sj_0000000000000001",
        kind="training",
        actor="studio-training",
        workspace="default",
        request_id=None,
        idempotency_key=None,
        experiment_sha256=None,
        admission=None,
        execution_model="process",
    ).record
    ledger.transition(created.job_id, "interrupted", reason="supervisor exited")
    ledger.close()
    manager = StudioJobManager(
        root=root,
        allowed_kinds=frozenset({"training"}),
        default_timeout_seconds=time_limit(60.0),
    )

    events = [_event(frame) for frame in stream_metrics(created.job_id, manager)]

    assert len(events) == 1
    assert events[0]["event"] == "interrupted"
    assert events[0]["data"] == {"message": "Training interrupted."}


def test_restarted_http_training_stream_replays_terminal_record(tmp_path: Path) -> None:
    """The public HTTP stream returns a retained training outcome once."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    record = manager.submit(
        kind="training",
        owner="studio-training",
        request_id=None,
        task=lambda _context: {"final_metrics": {"val_accuracy": 0.8}},
    )
    assert manager.wait(record.job_id, timeout_seconds=time_limit(30.0)).status == "completed"
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as restarted:
        response = restarted.get(f"/api/training/stream/{record.job_id}")

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        event = _event(response.text)
        assert event["event"] == "completed"
        assert event["data"] == {"val_accuracy": 0.8}
        assert isinstance(event["timestamp"], float)

        other = manager.submit(
            kind="analysis", owner="studio-analysis", request_id=None, task=lambda _context: {}
        )
        assert manager.wait(other.job_id, timeout_seconds=time_limit(30.0)).status == "completed"
        assert restarted.get(f"/api/training/status/{other.job_id}").status_code == 404
        other_stream = restarted.get(f"/api/training/stream/{other.job_id}")
        assert other_stream.status_code == 200
        assert _event(other_stream.text) == {
            "event": "error",
            "data": {"message": "Job not found"},
        }


def test_training_stream_requires_valid_bearer_under_route_policy(tmp_path: Path) -> None:
    """The browser stream endpoint accepts the same bearer identity as HTTP."""
    identities = tmp_path / "identities.json"
    identities.write_text(
        json.dumps(
            {
                "schema_version": "sc-neurocore.studio.identity.v1",
                "service_accounts": [
                    {
                        "principal_id": "training-viewer",
                        "roles": ["studio.viewer"],
                        "token_sha256": hashlib.sha256(b"training-token").hexdigest(),
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        enforce_route_policies=True,
        identity_file_path=str(identities),
        allow_header_principal=False,
    )
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    record = manager.submit(
        kind="training", owner="training-viewer", request_id=None, task=lambda _context: {}
    )
    assert manager.wait(record.job_id, timeout_seconds=time_limit(30.0)).status == "completed"
    with TestClient(app, base_url="http://127.0.0.1") as client:
        url = f"/api/training/stream/{record.job_id}"

        assert client.get(url).status_code == 401
        assert client.get(url, headers={"authorization": "Bearer wrong-token"}).status_code == 401
        response = client.get(url, headers={"authorization": "Bearer training-token"})

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert _event(response.text)["event"] == "completed"


def _training_manager(tmp_path: Path) -> StudioJobManager:
    """Return a manager of training jobs below ``tmp_path``."""
    return StudioJobManager(
        root=tmp_path / "jobs",
        allowed_kinds=frozenset({"training"}),
        default_timeout_seconds=time_limit(60),
    )


def _epoch(number: int, note: str = "x" * 900) -> dict[str, object]:
    """Return the event of one epoch, about a kilobyte long."""
    return {"event": "epoch", "data": {"epoch": number, "note": note}, "timestamp": float(number)}


def _finished_run(manager: StudioJobManager, write: Callable[[StudioJobContext], object]) -> str:
    """Run a training job that writes its event log, and return it once it has ended."""

    def task(context: StudioJobContext) -> dict[str, object]:
        write(context)
        return {"final_metrics": {"val_accuracy": 0.9}}

    record = manager.submit(kind="training", owner="studio-training", request_id=None, task=task)
    assert manager.wait(record.job_id, timeout_seconds=time_limit(60)).status == "completed"
    return record.job_id


def _log_path(tmp_path: Path, job_id: str) -> Path:
    """Return the event log of one run."""
    return tmp_path / "jobs" / job_id / TRAINING_EVENT_LOG_ARTIFACT_PATH


@pytest.mark.parametrize("ends_itself", [True, False], ids=["terminal-line", "no-terminal-line"])
def test_a_reopened_page_receives_the_whole_log_of_a_finished_run(
    tmp_path: Path, ends_itself: bool
) -> None:
    """A log of several slices arrives in order, each line once, then one terminal event."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    manager = cast(StudioJobManager, create_app(settings).state.studio_job_manager)
    logged = [_epoch(number) for number in range(300)]
    if ends_itself:
        logged.append({"event": "completed", "data": {"val_accuracy": 0.9}, "timestamp": 300.0})

    def write(context: StudioJobContext) -> None:
        for event in logged:
            context.append_artifact_event(TRAINING_EVENT_LOG_ARTIFACT_PATH, event)

    job_id = _finished_run(manager, write)
    assert _log_path(tmp_path, job_id).stat().st_size > 4 * _SLICE
    with TestClient(create_app(settings), base_url="http://127.0.0.1") as reopened:
        response = reopened.get(f"/api/training/stream/{job_id}")

        assert response.status_code == 200
        events = [_event(frame) for frame in response.text.split("\n\n") if frame]
        assert events[: len(logged)] == logged
        ends = events[300:]
        assert [(end["event"], end["data"]) for end in ends] == [
            ("completed", {"val_accuracy": 0.9})
        ]


@pytest.mark.parametrize("edge", ["between-lines", "within-a-character"])
def test_a_slice_may_end_anywhere_in_the_log(tmp_path: Path, edge: str) -> None:
    """An event is neither lost, doubled nor changed where one read ends and the next begins."""
    note = "€" * 300 + "a line\u2028and the next"
    logged = [_epoch(number, note) for number in range(200)]
    lines = [json.dumps(event, ensure_ascii=False).encode() + b"\n" for event in logged]
    cut = 0 if edge == "between-lines" else lines[40].index("€".encode()) + 1
    log = b" " * (_SLICE - len(b"".join(lines[:40])) - cut) + b"".join(lines)
    assert (log[_SLICE - 1 : _SLICE] == b"\n") == (edge == "between-lines")
    assert len(log) > 2 * _SLICE
    manager = _training_manager(tmp_path)
    job_id = _finished_run(
        manager, lambda context: context.write_artifact(TRAINING_EVENT_LOG_ARTIFACT_PATH, log)
    )

    events = [_event(frame) for frame in stream_metrics(job_id, manager)]

    assert events[:-1] == logged
    assert events[-1]["event"] == "completed"


def test_a_line_that_is_not_text_costs_only_itself(tmp_path: Path) -> None:
    """Bytes that are no UTF-8 are passed over like any other row that cannot be read."""
    first, last = (json.dumps(_epoch(number)).encode() + b"\n" for number in (1, 2))
    log = first + b'{"event": "epoch", "data": "\xff"}\n' + last
    manager = _training_manager(tmp_path)
    job_id = _finished_run(
        manager, lambda context: context.write_artifact(TRAINING_EVENT_LOG_ARTIFACT_PATH, log)
    )

    events = [_event(frame) for frame in stream_metrics(job_id, manager)]

    assert events[:-1] == [_epoch(1), _epoch(2)]
    assert events[-1]["event"] == "completed"


def test_a_line_that_is_no_event_costs_only_itself(tmp_path: Path) -> None:
    """A row that is no JSON, no object or empty is passed over, and the rows around it stay."""
    first, last = (json.dumps(_epoch(number)).encode() + b"\n" for number in (1, 2))
    log = first + b"no event\n" + b"[1, 2]\n" + b"   \n" + last
    manager = _training_manager(tmp_path)
    job_id = _finished_run(
        manager, lambda context: context.write_artifact(TRAINING_EVENT_LOG_ARTIFACT_PATH, log)
    )

    events = [_event(frame) for frame in stream_metrics(job_id, manager)]

    assert events[:-1] == [_epoch(1), _epoch(2)]
    assert events[-1]["event"] == "completed"


def test_an_event_longer_than_two_slices_arrives_whole(tmp_path: Path) -> None:
    """Slices that end no line are kept until the line ends."""
    logged = [_epoch(1), _epoch(2, "€" * _SLICE), _epoch(3)]
    log = b"".join(json.dumps(event, ensure_ascii=False).encode() + b"\n" for event in logged)
    assert len(log) > 3 * _SLICE
    manager = _training_manager(tmp_path)
    job_id = _finished_run(
        manager, lambda context: context.write_artifact(TRAINING_EVENT_LOG_ARTIFACT_PATH, log)
    )

    events = [_event(frame) for frame in stream_metrics(job_id, manager)]

    assert events[:-1] == logged
    assert events[-1]["event"] == "completed"


def test_lines_written_before_a_run_ends_reach_a_reader_that_saw_it_running(
    tmp_path: Path,
) -> None:
    """A run writes several slices and ends while its reader holds the last event it had."""
    manager = _training_manager(tmp_path)
    resume = threading.Event()

    def task(context: StudioJobContext) -> dict[str, object]:
        context.append_artifact_event(TRAINING_EVENT_LOG_ARTIFACT_PATH, _epoch(0))
        assert resume.wait(timeout=time_limit(30))
        for number in range(1, 300):
            context.append_artifact_event(TRAINING_EVENT_LOG_ARTIFACT_PATH, _epoch(number))
        return {"final_metrics": {}}

    record = manager.submit(kind="training", owner="studio-training", request_id=None, task=task)
    stream = stream_metrics(record.job_id, manager)
    events: list[dict[str, object]] = []
    try:
        while _epoch(0) not in events:
            events.append(_event(next(stream)))
        assert manager.record(record.job_id).status == "running"
        resume.set()
        assert manager.wait(record.job_id, timeout_seconds=time_limit(60)).status == "completed"
        events.extend(_event(frame) for frame in stream)
    finally:
        resume.set()
        stream.close()

    said = [event for event in events if event["event"] != "heartbeat"]
    assert said[:-1] == [_epoch(number) for number in range(300)]
    assert said[-1]["event"] == "completed"


def _reader_in_the_second_slice(tmp_path: Path) -> tuple[StudioJobManager, str, Iterator[str], int]:
    """Return a finished run of 300 epochs, its stream and the epochs read, one past a slice."""
    manager = _training_manager(tmp_path)

    def write(context: StudioJobContext) -> None:
        for number in range(300):
            context.append_artifact_event(TRAINING_EVENT_LOG_ARTIFACT_PATH, _epoch(number))

    job_id = _finished_run(manager, write)
    log = _log_path(tmp_path, job_id)
    seen = log.read_bytes()[:_SLICE].count(b"\n") + 1
    stream = stream_metrics(job_id, manager)
    assert [_event(next(stream)) for _ in range(seen)] == [_epoch(n) for n in range(seen)]
    return manager, job_id, stream, seen


@pytest.mark.parametrize("fate", ["deleted", "shortened", "purged"])
def test_a_log_that_goes_away_under_its_reader_ends_the_stream(tmp_path: Path, fate: str) -> None:
    """The reader keeps what it had of the log and is told the end instead of waiting for more."""
    manager, job_id, stream, seen = _reader_in_the_second_slice(tmp_path)
    log = _log_path(tmp_path, job_id)
    if fate == "deleted":
        log.unlink()
    elif fate == "shortened":
        with log.open("r+b") as handle:
            handle.truncate(10)
    else:
        manager.purge_terminal_record(job_id)

    rest = [_event(frame) for frame in stream]

    assert rest[:-1] == [_epoch(number) for number in range(seen, seen + len(rest) - 1)]
    assert seen + len(rest) - 1 < 300
    if fate == "purged":
        assert rest[-1] == {"event": "error", "data": {"message": "Job not found"}}
    else:
        assert (rest[-1]["event"], rest[-1]["data"]) == ("completed", {"val_accuracy": 0.9})


def test_a_log_that_can_no_longer_be_read_breaks_the_stream_off(tmp_path: Path) -> None:
    """A log replaced by a link out of the job's directory is refused, not waited for."""
    manager, job_id, stream, _ = _reader_in_the_second_slice(tmp_path)
    log = _log_path(tmp_path, job_id)
    log.rename(tmp_path / "elsewhere.jsonl")
    log.symlink_to(tmp_path / "elsewhere.jsonl")

    with pytest.raises(StudioJobArtifactUnavailable):
        list(stream)


def test_the_stream_of_a_run_whose_worker_did_not_stop_ends(tmp_path: Path) -> None:
    """A timed-out worker that adds a line for every one read cannot hold its reader."""
    manager = _training_manager(tmp_path)
    wanted: queue.Queue[int] = queue.Queue()
    written: queue.Queue[int] = queue.Queue()

    def task(context: StudioJobContext) -> dict[str, object]:
        for number in range(200):
            context.append_artifact_event(TRAINING_EVENT_LOG_ARTIFACT_PATH, _epoch(number))
        written.put(199)
        for number in iter(wanted.get, 0):
            context.append_artifact_event(TRAINING_EVENT_LOG_ARTIFACT_PATH, _epoch(number, ""))
            written.put(number)
        written.put(0)
        return {}

    record = manager.submit(
        kind="training",
        owner="studio-training",
        request_id=None,
        task=task,
        timeout_seconds=1.0,  # expires: the run has to end by its limit while its worker goes on
    )
    events: list[dict[str, object]] = []
    try:
        assert manager.wait(record.job_id, timeout_seconds=time_limit(60)).status == "timed_out"
        assert manager.unreaped_workers == (record.job_id,)
        assert written.get(timeout=time_limit(30)) == 199
        for frame in islice(stream_metrics(record.job_id, manager), 1000):
            events.append(_event(frame))
            wanted.put(199 + len(events))
            assert written.get(timeout=time_limit(30)) == 199 + len(events)
    finally:
        wanted.put(0)
    assert written.get(timeout=time_limit(30)) == 0

    assert events[-1]["event"] == "stopped"
    assert len(events) > 200
    assert [event["timestamp"] for event in events[:-1]] == list(range(len(events) - 1))


def test_a_long_log_is_not_held_in_memory(tmp_path: Path) -> None:
    """Reading eight mebibytes takes the memory of a slice, not that of the log."""
    line = json.dumps(_epoch(0)).encode() + b"\n"
    count = 8 * 1024 * 1024 // len(line)
    manager = _training_manager(tmp_path)
    job_id = _finished_run(
        manager,
        lambda context: context.write_artifact(TRAINING_EVENT_LOG_ARTIFACT_PATH, line * count),
    )

    tracemalloc.start()
    try:
        frames = sum(1 for _ in stream_metrics(job_id, manager))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert frames == count + 1
    assert peak < 1024 * 1024


def test_failed_weight_publication_overrides_worker_completion(tmp_path: Path) -> None:
    """A real trainer can finish its epoch and then fail to fit the checkpoint."""
    host = this_host()
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        job_max_artifact_bytes=16384,
        job_default_timeout_seconds=time_limit(60.0, host=host),
    )
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    with TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}) as client:
        response = client.post(
            "/api/training/start",
            json={
                "dataset": "synthetic",
                "epochs": 1,
                "batch_size": 1024,
                "hidden": [4],
                "timesteps": 1,
            },
        )
        assert response.status_code == 200, response.text
        job_id = response.json()["job_id"]
        record = manager.wait(job_id, timeout_seconds=settings.job_default_timeout_seconds + 1.0)
        assert record.execution_model == "process"
        assert record.status == "failed", (record.status, record.public_error, host)
        status = client.get(f"/api/training/status/{job_id}")
        assert status.status_code == 200
        assert status.json()["status"] == "failed"
        assert status.json()["error"] == record.public_error
        assert "size limit" in str(record.public_error)
        assert not status.json().get("weight_checkpoint")
        stream = client.get(f"/api/training/stream/{job_id}")
        assert stream.status_code == 200
        events = [_event(line) for line in stream.text.splitlines() if line.startswith("data:")]
        assert any(event["event"] == "epoch" for event in events)
        terminal = [
            event for event in events if event["event"] in {"completed", "error", "stopped"}
        ]
        assert [event["event"] for event in terminal] == ["error"]
        assert terminal[0]["data"] == {"message": record.public_error}


def test_cooperative_stop_replays_as_a_stop_without_a_failure(tmp_path: Path) -> None:
    """Replay a trainer's first stop boundary with the same outcome as the job."""
    root = tmp_path / "jobs"
    budget = time_limit(60.0, host=this_host())
    manager = StudioJobManager(
        root=root, allowed_kinds=frozenset({"training"}), default_timeout_seconds=budget
    )

    def train(context: StudioJobContext) -> dict[str, object]:
        """Stop the real trainer before the first batch and persist its events."""
        trainer = TrainingJob(
            {"dataset": "synthetic", "epochs": 1, "hidden": [4], "timesteps": 1},
            job_id=context.job_id,
            event_sink=lambda event: context.append_artifact_event(
                TRAINING_EVENT_LOG_ARTIFACT_PATH, event
            ),
        )
        trainer.stop()
        return trainer.run_blocking(context)

    job = manager.submit(kind="training", owner="operator", request_id=None, task=train)
    record = manager.wait(job.job_id, timeout_seconds=budget + 1.0)
    assert record.status == "cancelled", record.public_error
    log = root / job.job_id / TRAINING_EVENT_LOG_ARTIFACT_PATH
    stop = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
    assert stop["event"] == "stopped"
    assert "epoch" in stop["data"]

    manager.close()
    reopened = StudioJobManager(
        root=root, allowed_kinds=frozenset({"training"}), default_timeout_seconds=budget
    )
    status = get_training_status(job.job_id, reopened)
    assert status["status"] == "stopped"
    assert status["error"] is None
    events = [_event(frame) for frame in stream_metrics(job.job_id, reopened)]
    assert events[-1]["event"] == "stopped"
    assert events[-1]["data"] == {"message": "Training stopped."}
    reopened.close()


def test_stopped_training_survives_a_successful_wrapper_after_restart(tmp_path: Path) -> None:
    """A successful wrapper can report a stopped run in the retained training result."""
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    app = create_app(settings)
    manager = cast(StudioJobManager, app.state.studio_job_manager)

    def task(context: StudioJobContext) -> dict[str, object]:
        """Persist the last observed stop boundary before returning the wrapper result."""
        context.append_artifact_event(
            TRAINING_EVENT_LOG_ARTIFACT_PATH, {"event": "stopped", "data": {"epoch": 2}}
        )
        return {"training_status": "stopped"}

    with TestClient(app):
        job = manager.submit(kind="training", owner="studio-training", request_id=None, task=task)
        record = manager.wait(job.job_id, timeout_seconds=time_limit(30.0))
        assert record.status == "completed" and record.public_error is None

    reopened = create_app(settings)
    with TestClient(
        reopened, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    ) as client:
        status = client.get(f"/api/training/status/{job.job_id}")
        listing = client.get("/api/training/jobs")
        stream = client.get(f"/api/training/stream/{job.job_id}")
        stop = client.post("/api/training/stop", json={"job_id": job.job_id})
        assert (
            status.status_code
            == listing.status_code
            == stream.status_code
            == stop.status_code
            == 200
        )
        events = [_event(frame) for frame in stream.text.splitlines() if frame.startswith("data:")]
        assert len(events) == 1
        assert listing.json()[0]["job_id"] == job.job_id
        assert (
            status.json()["status"],
            listing.json()[0]["status"],
            events[0]["event"],
            stop.json()["status"],
        ) == ("stopped", "stopped", "stopped", "stopped")
        assert status.json()["error"] is None
        assert events[0]["data"] == {"message": "Training stopped."}
        retained = cast(StudioJobManager, reopened.state.studio_job_manager).record(job.job_id)
        assert retained.status == "completed"
        assert retained.result == {"training_status": "stopped"}
