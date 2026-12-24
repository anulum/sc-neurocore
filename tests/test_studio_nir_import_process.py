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
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import StudioRuntimeSettings
from sc_neurocore.studio.platform.jobs import StudioJobContext
from sc_neurocore.studio.platform.jobs_models import STUDIO_SEED_INPUT_DIR
from sc_neurocore.studio.platform.nir_import_process import (
    NIR_IMPORT_SEED,
    run_nir_import_process_task,
)
from tests import nir_file_support as files
from tests import nir_index_support as indexes
from tests.studio_seccomp_support import run_child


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
    """Return the processes that this one has started and not collected."""
    tasks = Path("/proc/self/task").iterdir()
    return {child for task in tasks for child in (task / "children").read_text().split()}


def _long_names(path: Path) -> Path:
    """Give a group many names that are longer than the path of a member may be."""
    files.write_graph(path)
    with h5py.File(path, "a", libver="latest") as handle:
        many = handle.create_group("node/metadata/many")
        for index in range(50):
            many[f"{index}" + "n" * 6_000] = h5py.SoftLink("/node")
    return path


@pytest.mark.parametrize(
    ("damaged", "status", "reason"),
    [
        (
            indexes.endless_name_index,
            "failed",
            "the process that read this NIR file ended without a graph",
        ),
        (
            indexes.endless_chunk_index,
            "completed",
            "'/node/nodes/w/weight' in this NIR file is not stored in full: "
            "a chunk of it cannot be read",
        ),
        (
            indexes.one_chunk_named_four_times,
            "completed",
            "'/node/nodes/w/weight' in this NIR file is not stored in full: "
            "a chunk of it cannot be read",
        ),
        (
            _long_names,
            "completed",
            "this NIR file holds a member whose path is longer than 4096 bytes",
        ),
    ],
)
def test_the_service_outlives_a_damaged_file(
    tmp_path: Path, damaged: Callable[[Path], Path], status: str, reason: str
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
            status,
        )
        assert _children() <= before
        imported = _import(client, files.write_graph(tmp_path / "graph.nir"))
        assert imported.status_code == 200
        assert [item["weight"] for item in imported.json()["graph"]["projections"]] == [0.5]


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
    with _studio(tmp_path, job_default_timeout_seconds=0.05) as client:
        response = _import(client, path)
        assert response.status_code == 422
        assert response.json() == {
            "detail": {"reason": "reading this NIR file takes longer than a job may run"}
        }
        (job,) = _jobs(client)
        assert job["status"] == "timed_out"
        assert _children() <= before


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
