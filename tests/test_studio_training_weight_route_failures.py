# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio training-weight route failure tests

"""Map training-weight restore failures through the public Studio API, from real states.

Each refusal comes from a real training job and its real artefacts: a stored
checkpoint record that is empty or lacks its weights artefact, a checkpoint the
job never published, a weights artefact damaged on disk after publication, a
restore worker that outlives the job timeout, and one that the operating system
has suspended. No part of Studio is replaced.

Two answers are not reached, by design, because no real record or worker
produces them. They stay under licensed pragmas that the coverage debt page
registers:

- ``training_status_unavailable`` on restore. The status is derived from the
  platform record's status enumeration, which is always a non-empty string.
- ``training_weight_attach_failed`` on warm and live attach. Every error the
  attach paths return has its own mapping, as a test here holds; the generic
  answer guards an error added later without one.

``Invalid input`` stands for a plain error of the separate storage service,
which ``test_studio_training_weight_isolated_limits.py`` provokes.
"""

from __future__ import annotations

import ast
import os
import signal
import sqlite3
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from io import BytesIO
from pathlib import Path
from typing import cast

import pytest
from fastapi import FastAPI
from pydantic import JsonValue
from starlette.testclient import TestClient

from sc_neurocore.studio import _training_attach
from sc_neurocore.studio.api import training_weights
from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION,
    TRAINING_WEIGHT_ARTIFACT_PATH,
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    write_training_weight_checkpoint,
)
from sc_neurocore.studio.platform.jobs_ledger_schema import LEDGER_FILENAME
from sc_neurocore.studio.platform.settings import DEFAULT_STUDIO_JOB_END_SECONDS
from tools.host_limits import time_limit

_CONFIG: dict[str, JsonValue] = {"dataset": "synthetic", "epochs": 2}

Checkpoint = Callable[[StudioJobContext], dict[str, JsonValue] | None]


def _client(
    tmp_path: Path,
    *,
    job_timeout_seconds: float | None = None,
    job_end_seconds: float = DEFAULT_STUDIO_JOB_END_SECONDS,
) -> TestClient:
    """Return a Studio client whose jobs and audit log stay in this test's directory."""
    settings = StudioRuntimeSettings(
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit" / "studio.jsonl"),
        job_default_timeout_seconds=(
            time_limit(60.0) if job_timeout_seconds is None else job_timeout_seconds
        ),
        job_end_seconds=job_end_seconds,
    )
    return TestClient(
        create_app(settings), base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"}
    )


def _manager(client: TestClient) -> StudioJobManager:
    """Return the job manager of the client's application."""
    return cast(StudioJobManager, cast(FastAPI, client.app).state.studio_job_manager)


def _weights() -> bytes:
    """Return a portable torch checkpoint like the one a training run publishes."""
    torch = pytest.importorskip("torch")
    payload = {
        "config": dict(_CONFIG),
        "final_metrics": {"train_accuracy": 0.75},
        "model_info": {"architecture": "64->10"},
        "model_state_dict": {"fc.weight": torch.zeros(2, 3), "fc.bias": torch.zeros(2)},
        "schema_version": STUDIO_TRAINING_TORCH_STATE_DICT_SCHEMA_VERSION,
    }
    buffer = BytesIO()
    torch.save(payload, buffer)
    return buffer.getvalue()


def _published(context: StudioJobContext) -> dict[str, JsonValue]:
    """Publish real weight and metadata artefacts and return their checkpoint record."""
    return write_training_weight_checkpoint(
        context,
        weights_payload=_weights(),
        config=_CONFIG,
        architecture="64->10",
        parameter_count=8,
        final_metrics={"train_accuracy": 0.75},
    ).to_public_dict()


def _training_job(manager: StudioJobManager, checkpoint: Checkpoint) -> str:
    """Run one real training job to completion and return its identifier.

    The job carries its own generous timeout, so a test may give the restore
    worker a short one without ending the source first.
    """

    def task(context: StudioJobContext) -> dict[str, object]:
        return {
            "training_status": "completed",
            "final_metrics": {"train_accuracy": 0.75},
            "weight_checkpoint": checkpoint(context),
        }

    source_timeout = time_limit(60.0)
    submitted = manager.submit(
        kind="training",
        owner="studio-training",
        request_id="req-train",
        task=task,
        timeout_seconds=source_timeout,
    )
    completed = manager.wait(submitted.job_id, timeout_seconds=source_timeout)
    assert completed.status == "completed", completed.error
    return completed.job_id


def _restore(client: TestClient, source_job_id: str) -> tuple[int, str]:
    """Request a restore of one source job and return the status and body."""
    response = client.post(
        "/api/studio/training/weight-restore", json={"source_job_id": source_job_id}
    )
    return response.status_code, response.text


def _borrowed_checkpoint(manager: StudioJobManager) -> dict[str, JsonValue]:
    """Return the real checkpoint record of a job that published its weights."""
    result = manager.record(_training_job(manager, _published)).result
    assert result is not None
    return dict(cast(dict[str, JsonValue], result["weight_checkpoint"]))


def test_an_empty_stored_checkpoint_is_refused_with_its_reason(tmp_path: Path) -> None:
    """Refuse an empty checkpoint record with the authored schema refusal."""
    client = _client(tmp_path)
    source = _training_job(_manager(client), lambda _context: {})

    status, body = _restore(client, source)

    assert status == 422
    assert '"detail":"Training weight checkpoint schema is unsupported."' in body


def test_a_stored_checkpoint_without_its_weights_artefact_is_refused_with_its_reason(
    tmp_path: Path,
) -> None:
    """Refuse a checkpoint record that names no weights artefact, before reading anything."""
    client = _client(tmp_path)
    manager = _manager(client)
    incomplete = _borrowed_checkpoint(manager)
    del incomplete["weights_artifact"]
    source = _training_job(manager, lambda _context: incomplete)

    status, body = _restore(client, source)

    assert status == 422
    assert '"detail":"Training weight checkpoint requires weights_artifact."' in body


def test_a_checkpoint_the_job_never_published_is_not_found(tmp_path: Path) -> None:
    """Answer 404 when a job records a valid checkpoint but holds none of its artefacts.

    The checkpoint record is a real one, published by another job; the source
    job only records it, so its own manifest declares no weight artefact.
    """
    client = _client(tmp_path)
    manager = _manager(client)
    borrowed = _borrowed_checkpoint(manager)
    source = _training_job(manager, lambda _context: borrowed)

    status, body = _restore(client, source)

    assert status == 404
    assert '"detail":"training_weight_artifact_not_found"' in body


def test_a_weights_artefact_damaged_on_disk_is_unavailable(tmp_path: Path) -> None:
    """Answer 409 without a path when the published weights no longer match their digest."""
    client = _client(tmp_path)
    source = _training_job(_manager(client), _published)
    [weights] = [
        path
        for path in (tmp_path / "jobs").rglob(Path(TRAINING_WEIGHT_ARTIFACT_PATH).name)
        if source in path.parts
    ]
    damaged = bytearray(weights.read_bytes())
    damaged[-1] ^= 0xFF
    weights.write_bytes(bytes(damaged))

    status, body = _restore(client, source)

    assert status == 409
    assert '"detail":"training_weight_artifact_unavailable"' in body
    assert str(tmp_path) not in body
    assert weights.name not in body


def test_a_restore_that_outlives_its_job_timeout_times_out(tmp_path: Path) -> None:
    """Answer 504 when the restore worker cannot finish within the configured job timeout.

    The worker is a separate process that imports torch before it reads the
    checkpoint, which takes far longer than a quarter of a second.
    """
    seconds = 0.25  # expires: the worker needs longer to start
    client = _client(tmp_path, job_timeout_seconds=seconds)
    source = _training_job(_manager(client), _published)

    status, body = _restore(client, source)

    assert status == 504
    assert '"detail":"studio_job_timed_out"' in body


def _worker_group(root: Path) -> int:
    """Return the process group of the one registered worker, once there is one."""
    deadline = time.monotonic() + time_limit(30.0)
    uri = f"file:{root / 'jobs' / LEDGER_FILENAME}?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as ledger:
        while True:
            rows = ledger.execute("SELECT group_id FROM job_workers").fetchall()
            if rows:
                [(group_id,)] = rows
                return int(group_id)
            assert time.monotonic() < deadline, "no worker was registered"
            time.sleep(0.005)


def test_a_suspended_restore_worker_is_reported_as_still_running(tmp_path: Path) -> None:
    """Answer 503 when the wait ends before the worker could be stopped, and stop it afterwards.

    A suspended process does not act on the request to stop, so it lives on through the two
    seconds that a worker is given to end by itself. The route is set to wait one second.
    """
    seconds = 2.0  # expires: the worker is suspended
    client = _client(tmp_path, job_timeout_seconds=seconds, job_end_seconds=1.0)
    manager = _manager(client)
    source = _training_job(manager, _published)
    with ThreadPoolExecutor(max_workers=1) as caller:
        answer = caller.submit(_restore, client, source)
        os.killpg(_worker_group(tmp_path), signal.SIGSTOP)
        status, body = answer.result(timeout=time_limit(60.0))

    assert status == 503
    assert '"detail":"studio_job_wait_exceeded"' in body
    [restore] = [record for record in manager.list_records() if record.job_id != source]
    assert manager.wait(restore.job_id, timeout_seconds=time_limit(30.0)).status == "timed_out"
    assert manager.unreaped_workers == ()


def _function(source: Path, name: str) -> ast.FunctionDef:
    """Return the definition of one function of a source file."""
    [found] = [
        node
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef) and node.name == name
    ]
    return found


@pytest.mark.parametrize(
    ("attach", "route"),
    [
        ("_start_training_attach", "api_studio_training_weight_restore_attach"),
        (
            "_request_live_training_weight_attach",
            "api_studio_training_weight_restore_attach_live",
        ),
    ],
)
def test_every_refusal_of_an_attach_has_an_answer_of_its_own(attach: str, route: str) -> None:
    """The route compares the error with every word the attach function can return in it."""
    refusals = {
        value.value
        for node in ast.walk(_function(Path(_training_attach.__file__), attach))
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values, strict=True)
        if isinstance(key, ast.Constant) and key.value == "error"
        if isinstance(value, ast.Constant)
    }
    answered = {
        constant.value
        for node in ast.walk(_function(Path(training_weights.__file__), route))
        if isinstance(node, ast.Compare)
        and isinstance(node.left, ast.Name)
        and node.left.id == "error"
        for constant in ast.walk(node)
        if isinstance(constant, ast.Constant) and isinstance(constant.value, str)
    }
    assert "training_job_not_found" in refusals
    assert refusals <= answered
