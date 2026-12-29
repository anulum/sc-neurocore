# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Studio API runtime builder contracts

"""The Studio API context builder's collaborators, responsibility split, and refusals."""

from __future__ import annotations

import ast
import sqlite3
import threading
from collections.abc import Iterator
from dataclasses import fields, replace
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI, HTTPException

from sc_neurocore.studio.api import runtime
from sc_neurocore.studio.api.decisions import RecordedDecisions
from sc_neurocore.studio.api.runtime import (
    StudioApiContext,
    build_studio_api_context,
    completed_job_response,
)
from sc_neurocore.studio.platform import (
    InMemoryAuditSink,
    JsonlAuditSink,
    StudioJobManager,
    StudioJobRecord,
    build_default_studio_runtime_settings,
)
from sc_neurocore.studio.platform.jobs_failures import authored_job_error
from sc_neurocore.studio.platform.jobs_ledger_schema import LEDGER_FILENAME
from sc_neurocore.studio.platform.jobs_models import StudioJobStatus
from tools.host_limits import time_limit

EXPECTED_RUNTIME_HELPERS = frozenset(
    {
        "_assemble_context",
        "_build_audit_sink",
        "_build_browser_guards",
        "_build_identity",
        "_build_job_manager",
        "_expose_on_app_state",
        "_job_receipt",
        "_refuse_incomplete_job",
        "build_studio_api_context",
        "completed_job_response",
    }
)

EXPOSED_COLLABORATORS = (
    "studio_capabilities",
    "studio_route_policies",
    "studio_audit_sink",
    "studio_identity_authenticator",
    "studio_browser_session_manager",
    "studio_browser_login_throttle",
    "studio_job_manager",
    "studio_policy_gateway",
)


def _top_level_functions(path: Path) -> set[str]:
    """Return top-level function names defined in ``path``."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _job_manager(context: StudioApiContext) -> StudioJobManager:
    """Return the context's local job manager, which every test here builds."""
    manager = context.studio_job_manager
    assert isinstance(manager, StudioJobManager)
    return manager


@pytest.fixture
def configured_context(tmp_path: Path) -> Iterator[StudioApiContext]:
    """Build the context on a configured job root and close its job manager afterwards.

    Parameters
    ----------
    tmp_path : Path
        The configured job root.

    Yields
    ------
    StudioApiContext
        The context the app was given.
    """
    settings = replace(build_default_studio_runtime_settings(), job_root_path=str(tmp_path))
    context = build_studio_api_context(FastAPI(), settings)
    yield context
    _job_manager(context).close()


def test_runtime_module_preserves_builder_and_runner_responsibility_split() -> None:
    """Context assembly and process-job execution stay separated by responsibility."""
    defined = _top_level_functions(Path(runtime.__file__))
    assert EXPECTED_RUNTIME_HELPERS.issubset(defined)


def test_a_context_is_made_from_the_parts_of_the_former_release(
    configured_context: StudioApiContext,
) -> None:
    """The recorded decisions come from the gateway, so no caller has to pass them.

    Parameters
    ----------
    configured_context : StudioApiContext
        The context whose parts are used again.
    """
    names = [part.name for part in fields(StudioApiContext) if part.init]
    assert names[-2:] == ["studio_policy_gateway", "eda_process_limits"]
    again = StudioApiContext(*(getattr(configured_context, name) for name in names))
    assert again.eda_process_limits == configured_context.eda_process_limits
    assert isinstance(again.studio_decisions, RecordedDecisions)


def test_a_configured_audit_log_path_gives_the_jsonl_sink(tmp_path: Path) -> None:
    """The context records policy decisions to the configured JSONL file.

    Parameters
    ----------
    tmp_path : Path
        Directory for the job root and the audit log.
    """
    settings = replace(
        build_default_studio_runtime_settings(),
        job_root_path=str(tmp_path / "jobs"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
    )
    context = build_studio_api_context(FastAPI(), settings)
    try:
        assert isinstance(context.studio_audit_sink, JsonlAuditSink)
    finally:
        _job_manager(context).close()


def test_without_an_audit_log_path_the_sink_stays_in_memory(
    configured_context: StudioApiContext,
) -> None:
    """Without an audit log path the context keeps its policy decisions in memory.

    Parameters
    ----------
    configured_context : StudioApiContext
        A context built without an audit log path.
    """
    assert isinstance(configured_context.studio_audit_sink, InMemoryAuditSink)


def test_a_configured_job_root_is_the_durable_root(
    configured_context: StudioApiContext, tmp_path: Path
) -> None:
    """A configured job root is the manager's root, and the manager reports it as configured.

    Parameters
    ----------
    configured_context : StudioApiContext
        A context built on ``tmp_path`` as its job root.
    tmp_path : Path
        The configured job root.
    """
    manager = _job_manager(configured_context)
    assert manager.root == tmp_path.resolve()
    assert manager.status().configured is True


def test_without_a_job_root_the_context_gets_a_private_scratch_root() -> None:
    """Without a configured root the job manager runs on this process's scratch root, not configured."""
    context = build_studio_api_context(FastAPI(), build_default_studio_runtime_settings())
    manager = _job_manager(context)
    try:
        assert manager.root.name.startswith("sc-neurocore-studio-jobs-")
        assert manager.status().configured is False
    finally:
        manager.close()


def _ended(status: StudioJobStatus, **fields: Any) -> StudioJobRecord:
    """Return the record of a job as the wait finds it."""
    return StudioJobRecord(
        job_id="sj_ended",
        kind="synthesis",
        owner="runtime-test",
        request_id=None,
        status=status,
        execution_model="process",
        created_at_utc="2026-11-14T00:00:00Z",
        **fields,
    )


@pytest.mark.parametrize(
    ("ended", "code", "detail"),
    [
        (_ended("pending"), 503, "studio_job_wait_exceeded"),
        (_ended("running"), 503, "studio_job_wait_exceeded"),
        (_ended("cancelling"), 503, "studio_job_wait_exceeded"),
        (_ended("timed_out"), 504, "studio_job_timed_out"),
        (_ended("failed", error=authored_job_error("It is damaged.")), 500, "It is damaged."),
        (_ended("failed", error="/home/operator/secret"), 500, "Studio job failed."),
        (_ended("cancelled"), 500, "Studio job ended as cancelled."),
        (_ended("completed"), 500, "Studio job ended as completed."),
        (_ended("failed", result={"kept": 1}), 500, "Studio job ended as failed."),
    ],
)
def test_a_job_without_a_result_is_refused(ended: StudioJobRecord, code: int, detail: str) -> None:
    """Every state other than a result has an answer, and a failure names its reason.

    Parameters
    ----------
    ended : StudioJobRecord
        The record at the end of the wait.
    code : int
        The expected HTTP status code.
    detail : str
        The fixed code of the answer, or the reason beside the code and the id.
    """
    with pytest.raises(HTTPException) as raised:
        completed_job_response(ended)
    failure = {"error": "studio_job_failed", "message": detail, "job_id": "sj_ended"}
    answer: tuple[int, object] = (raised.value.status_code, raised.value.detail)
    assert answer == (code, failure if code == 500 else detail)


def test_every_collaborator_is_exposed_on_the_app_state(tmp_path: Path) -> None:
    """The routers read the same collaborators from the app state as from the context.

    Parameters
    ----------
    tmp_path : Path
        The configured job root.
    """
    app = FastAPI()
    settings = replace(build_default_studio_runtime_settings(), job_root_path=str(tmp_path))
    context = build_studio_api_context(app, settings)
    try:
        assert app.state.studio_runtime_settings is context.settings
        for name in EXPOSED_COLLABORATORS:
            assert getattr(app.state, name) is getattr(context, name)
    finally:
        _job_manager(context).close()


def test_failed_process_exposes_only_the_public_error(configured_context: StudioApiContext) -> None:
    """Keep a real worker exception out of the synchronous response and its receipt.

    Parameters
    ----------
    configured_context : StudioApiContext
        Application with a fresh persistent job root.
    """
    with pytest.raises(HTTPException) as raised:
        configured_context.run_studio_process_job_sync(
            kind="synthesis",
            owner="runtime-test",
            task_path="tests.studio_job_tasks:process_failure_task",
            payload={},
            include_job_receipt=True,
        )
    (record,) = configured_context.studio_job_manager.list_records()
    failure = {
        "error": "studio_job_failed",
        "message": "Studio job failed.",
        "job_id": record.job_id,
    }
    answer: tuple[int, object] = (raised.value.status_code, raised.value.detail)
    assert answer == (500, failure)
    assert record.status == "failed" and record.result is None
    assert record.error is not None and "hidden local failure detail" in record.error


def test_worker_deadline_is_distinct_from_api_wait(tmp_path: Path) -> None:
    """Return a timeout only after the process supervisor records expiry.

    Parameters
    ----------
    tmp_path : Path
        Fresh job root for a worker with a short execution budget.
    """
    settings = replace(
        build_default_studio_runtime_settings(),
        job_root_path=str(tmp_path),
        job_default_timeout_seconds=1.0,  # expires: the job sleeps for a minute
    )
    context = build_studio_api_context(FastAPI(), settings)
    manager = _job_manager(context)
    try:
        with pytest.raises(HTTPException) as raised:
            context.run_studio_process_job_sync(
                kind="synthesis",
                owner="runtime-test",
                task_path="tests.studio_job_tasks:process_sleep_task",
                payload={"seconds": 60},
            )
        assert (raised.value.status_code, raised.value.detail) == (504, "studio_job_timed_out")
        (record,) = manager.list_records()
        assert record.status == "timed_out" and record.result is None
    finally:
        manager.close()


def test_a_job_whose_end_is_recorded_late_is_still_a_timed_out_job(tmp_path: Path) -> None:
    """The answer waits for the record of the end, which another writer can hold up.

    Parameters
    ----------
    tmp_path : Path
        Fresh job root, whose ledger a second connection locks for three seconds.
    """
    settings = replace(
        build_default_studio_runtime_settings(),
        job_root_path=str(tmp_path),
        job_default_timeout_seconds=0.5,  # expires: the job sleeps for a minute
    )
    context = build_studio_api_context(FastAPI(), settings)
    manager = _job_manager(context)
    finished = threading.Event()

    def hold_the_ledger() -> None:
        """Take the writer lock once the job runs, and give it back past its limit."""
        while not finished.wait(0.01):  # expires: asks again whether the job runs
            if [record.status for record in manager.list_records()] == ["running"]:
                with sqlite3.connect(tmp_path / LEDGER_FILENAME, isolation_level=None) as other:
                    other.execute("BEGIN IMMEDIATE")
                    finished.wait(3.0)  # expires: the job is past its half second by then
                    other.execute("ROLLBACK")
                other.close()
                return

    writer = threading.Thread(target=hold_the_ledger)
    writer.start()
    try:
        with pytest.raises(HTTPException) as raised:
            context.run_studio_process_job_sync(
                kind="synthesis",
                owner="runtime-test",
                task_path="tests.studio_job_tasks:process_sleep_task",
                payload={"seconds": 60},
            )
        assert (raised.value.status_code, raised.value.detail) == (504, "studio_job_timed_out")
    finally:
        finished.set()
        writer.join()
        manager.close()


def test_short_api_wait_leaves_a_cancellable_job(configured_context: StudioApiContext) -> None:
    """An impatient caller must not mark the longer-running worker as timed out.

    Parameters
    ----------
    configured_context : StudioApiContext
        Application whose manager retains the normal worker deadline.
    """
    caller = replace(
        configured_context,
        settings=replace(
            configured_context.settings,
            job_default_timeout_seconds=0.5,  # expires: the job sleeps for a minute
            job_end_seconds=1.0,
        ),
    )
    manager = configured_context.studio_job_manager
    try:
        with pytest.raises(HTTPException) as raised:
            caller.run_studio_process_job_sync(
                kind="synthesis",
                owner="runtime-test",
                task_path="tests.studio_job_tasks:process_sleep_task",
                payload={"seconds": 60},
            )
        assert (raised.value.status_code, raised.value.detail) == (503, "studio_job_wait_exceeded")
        (record,) = manager.list_records()
        assert record.status in {"pending", "running"} and record.result is None
    finally:
        for job in manager.list_records():
            manager.cancel(job.job_id)
            assert manager.wait(job.job_id, time_limit(300)).status == "cancelled"
