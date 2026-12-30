# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# Copyright (c) Concepts 1996-2026 Miroslav Sotek. All rights reserved.
# Copyright (c) Code 2020-2026 Miroslav Sotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore - Studio training sse

"""Focused suite: TestSSEStream from former test_studio_training.py."""

from __future__ import annotations

from sc_neurocore.studio import _training_stream as training_stream
from sc_neurocore.studio.platform.jobs import StudioJobCancelled
from sc_neurocore.studio.training import (
    TRAINING_EVENT_LOG_ARTIFACT_PATH,
    get_training_status,
    start_training,
    stop_training,
)
from tests.studio_seccomp_support import run_child
from tests.studio_reduced_interpreter import reduced_interpreter, run_in_reduced_interpreter
from collections.abc import Iterator
from importlib import import_module
from pathlib import Path
from typing import Any, cast
import json
import pytest
import threading
import time
from tests.studio_training_support import (
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    TestClient,
    TrainingJob,
    _register_job,
    create_app,
    stream_metrics,
)
from tests.studio_training_support import client as client
from tools.host_limits import time_limit

#: Source-owned training refusal raised when a recording changes under the run.
DATASET_REFUSAL = "event dataset files or sample metadata differ from the manifest"

#: A small synthetic run that finishes in a moment.
_TINY_RUN: dict[str, object] = {
    "dataset": "synthetic",
    "epochs": 1,
    "batch_size": 64,
    "hidden": [8],
    "timesteps": 2,
    "seed": 20260714,
}


#: Three public in-process runs, drained, then read through a manager that holds no record.
_VERDICTS = """
import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sc_neurocore.studio.platform.jobs import StudioJobManager
from sc_neurocore.studio.training import (
    get_training_status,
    start_training,
    stop_training,
    stream_metrics,
)

root, tiny, limit = Path(sys.argv[1]), json.loads(sys.argv[2]), float(sys.argv[3])


def finished(job_id):
    deadline = time.monotonic() + limit
    while (status := get_training_status(job_id))["status"] not in {"completed", "failed", "stopped"}:
        assert time.monotonic() < deadline, status
        time.sleep(0.05)
    return status


jobs = {"completed": start_training(tiny)["job_id"]}
jobs["stopped"] = start_training({**tiny, "epochs": 200})["job_id"]
stop = stop_training(jobs["stopped"])
jobs["failed"] = start_training({**tiny, "dataset": "mnist"})["job_id"]
runs = {name: finished(job_id) for name, job_id in jobs.items()}


def frames(job_id, manager=None):
    '''Read a whole subscription, including any history.'''
    return [
        json.loads(frame.removeprefix("data: ").strip())
        for frame in stream_metrics(job_id, manager)
    ]


for name, job_id in jobs.items():
    runs[name]["initial"] = frames(job_id)
manager = StudioJobManager(
    root=root, allowed_kinds=frozenset({"training"}), default_timeout_seconds=limit
)


def read(job_id):
    '''Time the stream itself, including the wait for a missing record.'''
    began = time.monotonic()
    replay = frames(job_id, manager)
    return replay, time.monotonic() - began


try:
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        readers = {name: pool.submit(read, job_id) for name, job_id in jobs.items()}
        for name, reader in readers.items():
            runs[name]["replay"], runs[name]["elapsed"] = reader.result(timeout=limit)
    records = len(manager.list_records())
finally:
    manager.close()
print(json.dumps({
    "torchvision_installed": importlib.util.find_spec("torchvision") is not None,
    "stop": stop,
    "records": records,
    "runs": runs,
}))
"""


def _frames(stream: Iterator[str]) -> list[dict[str, Any]]:
    """Decode every Server-Sent Events frame of one stream."""
    return [json.loads(frame.removeprefix("data: ").strip()) for frame in stream]


def _until_finished(job_id: str) -> dict[str, Any]:
    """Wait for an in-process run to end and return its public status."""
    deadline = time.monotonic() + time_limit(900)
    while (status := get_training_status(job_id))["status"] not in {
        "completed",
        "failed",
        "stopped",
    }:
        assert time.monotonic() < deadline, status
        time.sleep(0.05)
    return status


def test_drained_legacy_stream_keeps_the_owned_dataset_refusal(tmp_path: Path) -> None:
    """A public legacy run repeats its owned refusal, and no path, after its queue is drained."""
    result = run_child(
        "import json, os, sys, threading, time\n"
        "from pathlib import Path\n"
        "from sc_neurocore.datasets.encoders import EventBinning\n"
        "from sc_neurocore.datasets.manifest import build_manifest\n"
        "from sc_neurocore.datasets.splits import group_split\n"
        "from sc_neurocore.studio.event_training_contract import EventTrainingContract\n"
        "from sc_neurocore.studio.platform.jobs import StudioJobManager\n"
        "from sc_neurocore.studio.training import start_training, get_training_status, stream_metrics\n"
        "from tests.event_dataset_support import write_nmnist, nmnist_event_bytes\n"
        "from tests.studio_syscall_support import hold_system_calls, finish\n"
        "from tools.host_limits import time_limit\n"
        "root = Path(sys.argv[1])\n"
        "corpus = root / 'recordings'\n"
        "write_nmnist(corpus, {'train': {0: 3, 1: 2}})\n"
        "os.environ['SC_NEUROCORE_STUDIO_DATASET_ROOT'] = str(corpus)\n"
        "manifest = build_manifest('nmnist', corpus, version='generated-format-fixture')\n"
        "contract = EventTrainingContract(manifest,\n"
        "    group_split(manifest, fractions={'train': 0.6, 'evaluation': 0.4}, seed=7),\n"
        "    EventBinning(1.0, 4, 34, 34, 'merge'), 'train', 'evaluation')\n"
        "config = {'dataset': 'nmnist', 'epochs': 1, 'batch_size': 3, 'hidden': [4],\n"
        "    'timesteps': 4, 'seed': 7, 'event_data': contract.to_dict()}\n"
        "target = corpus / manifest.files[0].path\n"
        "main_thread, changed = threading.get_native_id(), []\n"
        "manager = StudioJobManager(root=root / 'empty-ledger',\n"
        "    allowed_kinds=frozenset({'training'}), default_timeout_seconds=time_limit(120))\n"
        "def decide(call):\n"
        "    if not changed and call.thread != main_thread and call.text(1) == str(target):\n"
        "        target.write_bytes(target.read_bytes() + nmnist_event_bytes([(1, 1, 0, 1000)]))\n"
        "        changed.append(True)\n"
        "    return None\n"
        "hold_system_calls(['openat'], decide)\n"
        "started = start_training(config)\n"
        "job = started['job_id']\n"
        "deadline = time.monotonic() + time_limit(300)\n"
        "while get_training_status(job)['status'] != 'failed':\n"
        "    assert time.monotonic() < deadline\n"
        "    time.sleep(0.01)\n"
        "status = get_training_status(job)\n"
        "decode = lambda frame: json.loads(frame.removeprefix('data: ').strip())\n"
        "initial = [decode(frame) for frame in stream_metrics(job)]\n"
        "replayed = [decode(frame) for frame in stream_metrics(job, manager)]\n"
        "finish({'changed': changed, 'status': status, 'initial': initial,\n"
        "    'replayed': replayed, 'durable_records': len(manager.list_records())})\n",
        arguments=(str(tmp_path),),
    )
    assert result["changed"] == [True]
    status = result["status"]
    assert isinstance(status, dict) and status["status"] == "failed"
    assert status["error"] == DATASET_REFUSAL
    initial = result["initial"]
    assert isinstance(initial, list) and initial[-1]["event"] == "error"
    assert initial[-1]["data"]["message"] == DATASET_REFUSAL
    replayed = result["replayed"]
    assert isinstance(replayed, list) and len(replayed) == 1
    assert replayed[0]["event"] == "error"
    assert replayed[0]["data"] == {"message": DATASET_REFUSAL}
    assert result["durable_records"] == 0
    assert str(tmp_path) not in json.dumps(result)


def test_http_stream_keeps_an_empty_terminal_event_without_inventing_an_error(
    tmp_path: Path,
) -> None:
    """A real job's empty stopped event passes through public SSE unchanged."""
    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    manager = cast(StudioJobManager, app.state.studio_job_manager)

    def task(context: StudioJobContext) -> dict[str, object]:
        """Persist the actual empty terminal event through the public context."""
        context.append_artifact_event(
            "training/events.jsonl", {"event": "stopped", "data": {}, "timestamp": 1.0}
        )
        return {"training_status": "stopped"}

    try:
        job = manager.submit(kind="training", owner="studio-training", request_id=None, task=task)
        record = manager.wait(job.job_id, timeout_seconds=time_limit(300))
        assert record.status == "completed" and record.public_error is None
        raw, end = manager.read_live_artifact_bytes(job.job_id, "training/events.jsonl", offset=0)
        assert end == len(raw) and raw
        persisted = json.loads(raw)
        assert persisted == {"event": "stopped", "data": {}, "timestamp": 1.0}
        response = TestClient(
            app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        ).get(f"/api/training/stream/{job.job_id}")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = [frame for frame in response.text.split("\n\n") if frame.strip()]
        assert len(frames) == 1
        assert json.loads(frames[0].removeprefix("data: ")) == persisted
        assert manager.status().active_count == 0 and manager.unreaped_workers == ()
    finally:
        manager._ledger.close()


@pytest.mark.parametrize("failure", ["os-error", "timeout"])
def test_http_stream_replays_real_failure_without_exposing_diagnostics(
    tmp_path: Path, failure: str
) -> None:
    """Real worker failure and timeout replay once through the public SSE endpoint."""
    app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    manager = cast(StudioJobManager, app.state.studio_job_manager)
    release = threading.Event()

    def task(context: StudioJobContext) -> dict[str, object]:
        """Fail for real: write an artefact under an over-long name, or run past the timeout."""
        if failure == "os-error":
            context.write_artifact("x" * 300, b"data")
        else:
            while not release.wait(0.01):  # expires: asks again whether to end
                context.check_cancelled()
        return {}

    limit = time_limit(120)
    if failure == "timeout":
        limit = 0.1  # expires: the task goes on until it is stopped
    record = manager.submit(
        kind="training",
        owner="studio-training",
        request_id=None,
        task=task,
        timeout_seconds=limit,
    )
    try:
        outcome = manager.wait(record.job_id, timeout_seconds=time_limit(300))
        assert outcome.status == ("failed" if failure == "os-error" else "timed_out")
        assert outcome.error is not None
        if failure == "os-error":
            assert str(tmp_path) in outcome.error
        response = TestClient(
            app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
        ).get(f"/api/training/stream/{record.job_id}")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        frames = [frame for frame in response.text.split("\n\n") if frame.strip()]
        assert len(frames) == 1
        event = json.loads(frames[0].removeprefix("data: "))
        assert event["event"] == ("error" if failure == "os-error" else "stopped")
        assert event["data"] == {"message": outcome.public_error}
        assert str(tmp_path) not in response.text
        assert manager.status().active_count == 0 and manager.unreaped_workers == ()
    finally:
        release.set()
        manager._ledger.close()


class TestSSEStream:
    """Exercise training stream and terminal projection compatibility."""

    def test_stream_nonexistent_job(self, client: TestClient) -> None:
        """A missing training job emits an error stream response."""
        r = client.get("/api/training/stream/nonexistent")
        assert r.status_code == 200
        content = r.text
        assert "error" in content or "not found" in content.lower()

    def test_stream_endpoint_returns_event_stream(self, client: TestClient) -> None:
        """The training endpoint supplies the SSE media type."""
        start = client.post(
            "/api/training/start",
            json={"epochs": 2, "dataset": "synthetic", "batch_size": 32},
        )
        job_id = start.json()["job_id"]
        # Give it a moment to produce events
        time.sleep(0.5)
        r = client.get(f"/api/training/stream/{job_id}")
        assert r.headers.get("content-type", "").startswith("text/event-stream")

    def test_stream_metrics_tails_process_worker_event_log(self, tmp_path: Path) -> None:
        """The public stream repeats a process worker's own event log, then the sealed record's end.

        The run starts through the public route, so Studio itself runs the
        worker in a process of its own and registers the parent's proxy.
        """
        app = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
        manager = cast(StudioJobManager, app.state.studio_job_manager)
        client = TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})
        try:
            job_id = client.post("/api/training/start", json=_TINY_RUN).json()["job_id"]
            sealed = manager.wait(job_id, timeout_seconds=time_limit(900))
            payload, _offset = manager.read_live_artifact_bytes(
                job_id, TRAINING_EVENT_LOG_ARTIFACT_PATH, offset=0
            )
            response = client.get(f"/api/training/stream/{job_id}")
        finally:
            manager.close()
        logged = [json.loads(line) for line in payload.decode().splitlines()]
        frames = [
            json.loads(frame.removeprefix("data: "))
            for frame in response.text.split("\n\n")
            if frame.strip()
        ]

        assert sealed.status == "completed"
        assert logged
        assert frames[: len(logged)] == logged
        assert frames[-1]["event"] == "completed"
        assert frames[-1]["data"] == cast(dict[str, object], sealed.result)["final_metrics"]

    def test_a_stopped_proxy_waits_for_the_sealed_record_instead_of_closing(
        self, tmp_path: Path
    ) -> None:
        """The stream used to end after heartbeats when the proxy finished first.

        The browser then kept the run "running" and every follow-up action
        disabled. A stop request leaves the record cancelling while the proxy
        already reads stopped; the worker here reaches its stop boundary only
        when the test lets it, and the stream waits for that sealed record.

        Section 8: the record's task is a workload that honours the stop only
        once released, as a worker whose next training boundary is far away
        does. A real run cannot hold that boundary open for a known time
        here: Studio's own worker body in the manager's thread mode stayed
        cancelling 0.17 to 1.4 s with one 400-sample batch per epoch at 512
        hidden units and 100 steps (0.9 GB), often under the stream's 1 s poll,
        and 0.87 to 4.5 s only at 1024 units and 200 steps (2.5 GB), too much
        memory for a parallel suite; a process-backed run is stopped by its
        supervisor within 40 ms. No public route pairs a proxy with a
        thread-mode record, so the proxy is registered as Studio's start path
        does for a process-backed run; its state is only what the product
        gives it.
        """
        manager = StudioJobManager(
            root=tmp_path / "jobs",
            allowed_kinds=frozenset({"training"}),
            default_timeout_seconds=time_limit(120),
        )
        release = threading.Event()

        def task(context: StudioJobContext) -> dict[str, object]:
            """Reach the stop boundary only once released, then honour the stop."""
            release.wait(timeout=time_limit(300))
            if context.cancelled:
                raise StudioJobCancelled("Studio training job was stopped.")
            return {"training_status": "completed"}

        record = manager.submit(
            kind="training", owner="studio-training", request_id=None, task=task
        )
        _register_job(TrainingJob(_TINY_RUN, job_id=record.job_id))
        assert stop_training(record.job_id, manager) == {
            "job_id": record.job_id,
            "status": "stopping",
        }
        assert get_training_status(record.job_id, manager)["status"] == "stopped"
        frames: list[dict[str, object]] = []

        def consume() -> None:
            """Collect every streamed metrics frame."""
            frames.extend(_frames(stream_metrics(record.job_id, manager)))

        reader = threading.Thread(target=consume)
        started = time.monotonic()
        reader.start()
        time.sleep(1.5)
        assert reader.is_alive()
        release.set()
        sealed = manager.wait(record.job_id, timeout_seconds=time_limit(300))
        reader.join(timeout=time_limit(300))
        elapsed = time.monotonic() - started

        assert sealed.status == "cancelled"
        assert not reader.is_alive()
        assert frames[-1]["event"] == "stopped"
        assert elapsed < float(training_stream.PROXY_TERMINAL_GRACE_POLLS)

    def test_without_a_manager_a_drained_proxy_stream_ends_silently(self) -> None:
        """The first late reader of a finished run is handed its history; a later one, nothing."""
        job_id = start_training(_TINY_RUN)["job_id"]
        _until_finished(job_id)

        assert _frames(stream_metrics(job_id))[-1]["event"] == "completed"
        assert _frames(stream_metrics(job_id)) == []

    def test_a_drained_run_without_a_record_ends_with_how_the_proxy_ended(
        self, tmp_path: Path
    ) -> None:
        """With a manager that holds no record, a drained stream ends with the proxy's verdict.

        In an interpreter where torchvision is genuinely not installed, three
        public in-process runs end completed, stopped and failed, the last
        refused because MNIST needs torchvision. A first reader drains each
        one's history. A later reader with a manager waits the product's own
        grace window of ``PROXY_TERMINAL_GRACE_POLLS`` polls of one second for
        a record that never appears, then says how the run ended; the three
        readers run together and each is timed.
        """
        import_module("torch")
        bound = float(training_stream.PROXY_TERMINAL_GRACE_POLLS)
        python = reduced_interpreter(tmp_path / "without-torchvision", withheld=["torchvision"])

        answer = run_in_reduced_interpreter(
            python,
            _VERDICTS,
            str(tmp_path / "jobs"),
            json.dumps(_TINY_RUN),
            str(time_limit(300)),
        )

        assert answer["torchvision_installed"] is False
        runs = cast(dict[str, dict[str, Any]], answer["runs"])
        assert {name: run["status"] for name, run in runs.items()} == {
            "completed": "completed",
            "stopped": "stopped",
            "failed": "failed",
        }
        assert answer["records"] == 0
        assert answer["stop"] == {"job_id": runs["stopped"]["job_id"], "status": "stopping"}
        for name, run in runs.items():
            assert bound - 1.0 <= run["elapsed"] < bound + 20.0
            terminal = "error" if name == "failed" else name
            assert run["initial"][-1]["event"] == terminal
            assert [frame["event"] for frame in run["replay"]] == [terminal]
        completed = runs["completed"]
        assert [f["data"]["epoch"] for f in completed["initial"] if f["event"] == "epoch"] == [0]
        assert completed["initial"][-1]["data"] == completed["final_metrics"]
        assert completed["replay"][0]["data"] == completed["final_metrics"]
        assert runs["stopped"]["replay"][0]["data"] == {}
        refusal = runs["failed"]["error"]
        assert "needs torchvision" in refusal
        assert runs["failed"]["initial"][-1]["data"]["message"] == refusal
        assert runs["failed"]["replay"][0]["data"] == {"message": refusal}
