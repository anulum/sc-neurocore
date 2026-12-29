# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — NIR import in a worker process tests

"""Import real NIR files, also damaged ones, through the route and its worker process."""

from __future__ import annotations

import base64
import os
import signal
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import CodeType, FrameType
from typing import Any, cast

import h5py
import numpy as np
import pytest
from fastapi import FastAPI
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.network_nir import NIRMappingRefused
from sc_neurocore.studio.platform import StudioJobManager, StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.jobs_ledger_schema import TERMINAL_STATUSES
from sc_neurocore.studio.platform.jobs_models import (
    STUDIO_SEED_INPUT_DIR,
    StudioJobRecord,
    StudioJobStatus,
)
from sc_neurocore.studio.platform.jobs_worker_registration import start_worker_registration
from sc_neurocore.studio.platform.nir_import_process import (
    NIR_IMPORT_PROCESS_TASK,
    NIR_IMPORT_SEED,
    imported_nir_graph,
    run_nir_import_process_task,
)
from sc_neurocore.studio.platform.storage_named_tasks import resolve_named_studio_task
from tests import nir_file_support as files
from tests import nir_index_support as indexes
from tests.studio_seccomp_support import run_child
from tools.host_limits import time_limit


@contextmanager
def _studio(folder: Path, **changes: Any) -> Iterator[TestClient]:
    settings = StudioRuntimeSettings(
        job_root_path=str(folder / "jobs"),
        audit_log_path=str(folder / "audit.jsonl"),
        **changes,
    )
    with TestClient(
        create_app(settings),
        base_url="http://127.0.0.1",
        headers={"sec-fetch-site": "none"},
    ) as http:
        yield http


def _import(client: TestClient, path: Path) -> Any:
    content = base64.b64encode(path.read_bytes()).decode("ascii")
    return client.post("/api/graph/import-nir", json={"content_base64": content})


def _jobs(client: TestClient) -> list[dict[str, Any]]:
    listed: list[dict[str, Any]] = client.get("/api/studio/jobs").json()["jobs"]
    return listed


def _children() -> set[str]:
    """Return the processes that this one has started and not collected.

    A thread that ends while they are read leaves its children to another thread, which may
    have been read before, so all are read again.
    """
    while True:
        tasks = Path("/proc/self/task").iterdir()
        try:
            return {child for task in tasks for child in (task / "children").read_text().split()}
        except (FileNotFoundError, ProcessLookupError):
            continue


def _long_names(path: Path) -> Path:
    """Give a group many names that are longer than the path of a member may be."""
    files.write_graph(path)
    with h5py.File(path, "a", libver="latest") as handle:
        many = handle.create_group("node/metadata/many")
        for index in range(50):
            many[f"{index}" + "n" * 6_000] = h5py.SoftLink("/node")
    return path


@pytest.mark.parametrize(
    ("damaged", "reason"),
    [
        (
            indexes.endless_name_index,
            "'/node/nodes/w/more' in this NIR file has a damaged index",
        ),
        (
            indexes.endless_chunk_index,
            "'/node/nodes/w/weight' in this NIR file has a damaged index",
        ),
        (
            indexes.one_chunk_named_four_times,
            "'/node/nodes/w/weight' in this NIR file is not stored in full: "
            "a chunk of it cannot be read",
        ),
        (
            _long_names,
            "this NIR file holds a member whose path is longer than 4096 bytes",
        ),
    ],
)
def test_the_service_outlives_a_damaged_file(
    tmp_path: Path, damaged: Callable[[Path], Path], reason: str
) -> None:
    """The file is refused, no process is left, and the next file is imported."""
    before = _children()
    with _studio(tmp_path) as client:
        refused = _import(client, damaged(tmp_path / "damaged.nir"))
        assert (refused.status_code, refused.json()) == (422, {"detail": {"reason": reason}})
        (job,) = _jobs(client)
        assert (job["kind"], job["owner"], job["status"]) == (
            "analysis",
            "studio-nir-import",
            "completed",
        )
        assert _children() <= before
        imported = _import(client, files.write_graph(tmp_path / "graph.nir"))
        assert imported.status_code == 200
        assert [item["weight"] for item in imported.json()["graph"]["projections"]] == [0.5]


def test_the_catalogue_of_tasks_describes_the_job_of_the_route(tmp_path: Path) -> None:
    """Isolated storage admits the import by its row there, so the row has to name this job."""
    row = resolve_named_studio_task("graph.import_nir", authorized_route="/api/graph/import-nir")
    with _studio(tmp_path) as client:
        assert _import(client, files.write_graph(tmp_path / "graph.nir")).status_code == 200
        (job,) = _jobs(client)
    assert (job["kind"], job["owner"]) == (row.kind, row.owner)
    assert row.task_path == NIR_IMPORT_PROCESS_TASK


def test_an_index_with_needless_levels_is_read(tmp_path: Path) -> None:
    """Such a file holds all its values; only a walk over its index would never end."""
    with _studio(tmp_path) as client:
        plain = _import(client, files.write_graph(tmp_path / "graph.nir"))
        levels = _import(client, indexes.index_with_levels(tmp_path / "levels.nir", 5))
    assert (plain.status_code, levels.status_code) == (200, 200)
    assert levels.json() == plain.json()
    assert set(plain.json()) == {"graph", "origin", "notes"}


def test_an_import_that_takes_too_long_is_refused(tmp_path: Path) -> None:
    """The time limit of a job ends the worker, and the caller learns why there is no graph."""
    before = _children()
    path = files.write_graph(tmp_path / "graph.nir")
    limit = 0.05  # expires: the worker needs longer
    with _studio(tmp_path, job_default_timeout_seconds=limit) as client:
        response = _import(client, path)
        assert response.status_code == 422
        assert response.json() == {
            "detail": {"reason": "reading this NIR file takes longer than a job may run"}
        }
        (job,) = _jobs(client)
        assert job["status"] == "timed_out"
        assert _children() <= before


@contextmanager
def _supervisor_held_in(code: CodeType) -> Iterator[threading.Event]:
    """Hold the thread that supervises a job where it enters a function; the event says when."""
    entered, released = threading.Event(), threading.Event()
    previous = threading.getprofile()

    def hold(frame: FrameType, event: str, argument: object) -> None:
        if event == "call" and frame.f_code is code:
            entered.set()
            released.wait(time_limit(60.0))

    threading.setprofile(hold)
    try:
        yield entered
    finally:
        released.set()
        threading.setprofile(previous)


@pytest.mark.parametrize(
    ("status", "held_in"),
    [
        ("pending", StudioJobManager._run_process_supervised),
        ("running", start_worker_registration),
        ("cancelling", StudioJobManager._run_process_supervised),
    ],
)
def test_an_import_that_has_not_ended_is_no_fault_of_the_file(
    tmp_path: Path, status: str, held_in: Any
) -> None:
    """The caller may try again; "ended without a graph" would blame the file."""
    before = _children()
    path = files.write_graph(tmp_path / "graph.nir")
    seconds = 3.0  # expires: the thread that supervises the job is held
    with _studio(tmp_path, job_default_timeout_seconds=seconds, job_end_seconds=1.0) as client:
        with ThreadPoolExecutor(1) as caller, _supervisor_held_in(held_in.__code__) as held:
            answer = caller.submit(_import, client, path)
            assert held.wait(time_limit(60.0))
            (job,) = _jobs(client)
            if status == "cancelling":
                stopped = client.post(f"/api/studio/jobs/{job['job_id']}/cancel")
                assert stopped.json()["status"] == "cancelling"
            response = answer.result(time_limit(60.0))
            assert (response.status_code, response.json()) == (
                503,
                {"detail": "studio_job_wait_exceeded"},
            )
            assert [item["status"] for item in _jobs(client)] == [status]
        manager = cast(StudioJobManager, cast(FastAPI, client.app).state.studio_job_manager)
        ended = manager.wait(job["job_id"], timeout_seconds=time_limit(60.0))
        assert ended.status in TERMINAL_STATUSES
        assert _children() <= before


def test_the_service_outlives_a_worker_that_is_killed(tmp_path: Path) -> None:
    """A file that ends its process gives an answer, and the next file is imported."""
    before = _children()
    path = files.write_graph(tmp_path / "graph.nir")
    with _studio(tmp_path) as client:
        with (
            ThreadPoolExecutor(1) as caller,
            _supervisor_held_in(start_worker_registration.__code__) as held,
        ):
            answer = caller.submit(_import, client, path)
            assert held.wait(time_limit(60.0))
            workers = _children() - before
            assert workers
            for worker in workers:
                os.kill(int(worker), signal.SIGKILL)
        response = answer.result(time_limit(60.0))
        assert (response.status_code, response.json()) == (
            422,
            {"detail": {"reason": "the process that read this NIR file ended without a graph"}},
        )
        assert [job["status"] for job in _jobs(client)] == ["failed"]
        assert _children() <= before
        assert _import(client, path).status_code == 200


def test_a_file_above_the_limit_of_a_job_starts_no_job(tmp_path: Path) -> None:
    """An operator can lower the size of the files that a job may take."""
    path = files.write_graph(tmp_path / "graph.nir")
    with _studio(tmp_path, job_max_artifact_bytes=1000) as client:
        response = _import(client, path)
        assert response.status_code == 422
        assert response.json() == {"detail": {"reason": "the NIR file is larger than 1000 bytes"}}
        assert _jobs(client) == []


def _job_with(folder: Path, content: bytes) -> StudioJobContext:
    """Return the context of a job whose folder of inputs holds one uploaded file."""
    seeds = folder / STUDIO_SEED_INPUT_DIR
    seeds.mkdir()
    (seeds / NIR_IMPORT_SEED).write_bytes(content)
    return StudioJobContext(
        job_id="nir-import",
        work_dir=folder,
        cancel_event=threading.Event(),
        max_artifact_bytes=1 << 24,
    )


def test_the_task_returns_the_graph_or_the_reason(tmp_path: Path) -> None:
    """A refusal is an answer of the task; its text was written for the caller."""
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir()
    bad.mkdir()
    content = files.write_graph(tmp_path / "graph.nir").read_bytes()
    graph: Any = run_nir_import_process_task(_job_with(good, content), {})
    assert [item["weight"] for item in graph["graph"]["projections"]] == [0.5]
    assert graph["origin"] == "foreign"
    assert run_nir_import_process_task(_job_with(bad, content[:9000]), {}) == {
        "refused": "the file is not a readable NIR graph"
    }


@pytest.mark.parametrize(
    ("status", "result"), [("failed", {"graph": {}}), ("completed", None)], ids=["failed", "empty"]
)
def test_only_a_completed_record_with_a_result_has_a_graph(
    status: StudioJobStatus, result: dict[str, object] | None
) -> None:
    """Neither the status nor the result alone says that there is a graph."""
    record = StudioJobRecord(
        job_id="nir-import",
        kind="analysis",
        owner="studio-nir-import",
        request_id=None,
        status=status,
        execution_model="process",
        created_at_utc="2026-12-25T00:00:00Z",
        result=result,
    )
    with pytest.raises(NIRMappingRefused, match="ended without a graph$"):
        imported_nir_graph(record)


def test_the_task_refuses_a_file_that_its_memory_does_not_hold(tmp_path: Path) -> None:
    """The values pass the check of their size, and the process has less memory left."""
    path = files.write_graph(tmp_path / "graph.nir")
    with h5py.File(path, "a") as handle:
        handle.create_dataset(
            "node/metadata/zeros", data=np.zeros(12_000_000), chunks=(100_000,), compression="gzip"
        )
    _job_with(tmp_path, path.read_bytes())
    result = run_child(
        "import json, resource, sys, threading\n"
        "from pathlib import Path\n"
        "import nir\n"
        "from sc_neurocore.studio.platform.jobs import StudioJobContext\n"
        "from sc_neurocore.studio.platform.nir_import_process import run_nir_import_process_task\n"
        "context = StudioJobContext(job_id='nir-import', work_dir=Path(sys.argv[1]),\n"
        "    cancel_event=threading.Event(), max_artifact_bytes=1 << 24)\n"
        "used = int(open('/proc/self/status').read().split('VmData:')[1].split()[0]) * 1024\n"
        "resource.setrlimit(resource.RLIMIT_DATA, (used + 50_000_000,) * 2)\n"
        "print(json.dumps(run_nir_import_process_task(context, {})))\n",
        arguments=(str(tmp_path),),
    )
    assert result == {"refused": "reading this NIR file needs more memory than a job may take"}
