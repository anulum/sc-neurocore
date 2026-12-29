# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — purge of audit quarantine archives at the storage service

"""The purge route answers in full when the storage service refuses, fails or is lost.

The archives are written by the real launcher and its named worker, sealed by the
storage service's own dispatch over a real ledger, and purged through the route.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
import socket
import threading
from typing import NamedTuple

from fastapi import FastAPI
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.api.audit import build_audit_router
from sc_neurocore.studio.api.runtime import build_studio_api_context
from sc_neurocore.studio.api.security import install_studio_security_middleware
from sc_neurocore.studio.platform import purge_studio_audit_quarantine_archive_prune_candidates
from sc_neurocore.studio.platform.jobs_ledger import StudioJobLedger
from sc_neurocore.studio.platform.policy_models import Principal
from sc_neurocore.studio.platform.settings import StudioRuntimeSettings
from sc_neurocore.studio.platform.storage_isolated_jobs import IsolatedJobManager
from sc_neurocore.studio.platform.storage_requester import delegated
from tests.studio_audit_quarantine_support import _quarantine_export_payload
from tests.studio_storage_generation_runs import api_runtime
from tests.studio_storage_generation_runs import base as base
from tests.studio_storage_generation_runs import launcher as launcher
from tests.studio_storage_generation_runs import ledger as ledger
from tests.studio_storage_generation_support import Authority
from tests.studio_storage_launcher_support import Launcher
from tests.test_studio_audit_quarantine_purge import note_another_folder
from tests.test_studio_storage_isolated_jobs import _configuration, request_on

from tools.host_limits import time_limit

ARCHIVE = "/api/studio/audit/quarantine/archive"
STOPPED = "The purge had stopped before it came to this archive."


class Studio(NamedTuple):
    """A Studio on the storage service that holds four archives.

    Parameters
    ----------
    client : TestClient
        A client with the administrator's role.
    authority : Authority
        The storage service.
    manager : IsolatedJobManager
        The job manager of the Studio.
    archives : list[str]
        The job ids of the archives, the oldest first.
    jobs : Path
        Where the storage service keeps the folders of the jobs.
    ended : threading.Event
        Set it, and nobody listens for the Studio at the socket of the storage service.
    """

    client: TestClient
    authority: Authority
    manager: IsolatedJobManager
    archives: list[str]
    jobs: Path
    ended: threading.Event

    def purge(self) -> dict[str, list[dict[str, str]]]:
        """Purge every archive but the newest and return the answer."""
        request = {"retain_latest": 1, "reviewed_job_ids": self.archives[:3]}
        response = self.client.post(f"{ARCHIVE}/purge", json=request)
        assert response.status_code == 200, response.text
        assert str(self.jobs) not in response.text
        body: dict[str, list[dict[str, str]]] = response.json()
        return body


@pytest.fixture
def studio(base: Path, launcher: Launcher, ledger: StudioJobLedger) -> Iterator[Studio]:
    """Write four archives through the storage service and mount the audit routes on it."""
    authority, ended = Authority(ledger), threading.Event()

    def connect() -> socket.socket:
        """Reach the storage service, or the place of its socket after it has ended."""
        if ended.is_set():
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as channel:
                channel.connect(str(base / "sock" / "storage.sock"))
        return authority.connect()

    manager = IsolatedJobManager(
        # One case lets the time for an answer run out, so it is short and follows the host.
        replace(
            api_runtime(base, authority, transfer_timeout_seconds=time_limit(10.0)),
            connect=connect,
        ),
        _configuration(base),
        allowed_kinds=frozenset({"evidence"}),
        default_timeout_seconds=time_limit(120.0),
    )
    archives = [_archive(manager) for _ in range(4)]
    application = FastAPI()
    context = build_studio_api_context(
        application,
        StudioRuntimeSettings(
            enforce_route_policies=True,
            job_root_path=str(base / "unused-context-jobs"),
            audit_log_path=str(base / "audit.jsonl"),
            benchmark_databank_path=str(base / "databank.jsonl"),
        ),
    )
    context.studio_job_manager = manager
    application.state.studio_job_manager = manager
    install_studio_security_middleware(application, context)
    application.include_router(build_audit_router(context))
    headers = {
        "x-studio-principal": "operator",
        "x-studio-roles": "studio.admin",
        "sec-fetch-site": "none",
    }
    with TestClient(application, base_url="http://127.0.0.1", headers=headers) as client:
        yield Studio(client, authority, manager, archives, ledger.path.parent, ended)


def _archive(manager: IsolatedJobManager) -> str:
    """Let a worker write one more archive and return its job id."""
    with request_on(ARCHIVE):
        job_id = manager.submit_process_task(
            kind="evidence",
            owner="studio-audit-quarantine",
            request_id="trace-1",
            task_path="sc_neurocore.studio.api.audit_archive_jobs:execute_quarantine_archive_task",
            payload={"quarantine_export": _quarantine_export_payload()},
        ).job_id
    with request_on("/api/studio/jobs", "GET"):
        finished = manager.wait(job_id, time_limit(60.0))
    assert finished.status == "completed", finished.error
    return job_id


def _jobs(entries: list[dict[str, str]]) -> list[str]:
    """Return the job ids of the entries of an answer."""
    return [entry["job_id"] for entry in entries]


def test_a_refusal_of_the_storage_service_does_not_end_the_purge(studio: Studio) -> None:
    """The service refuses the second of three archives, and the third goes nevertheless."""
    oldest, blocked, latest, newest = studio.archives
    (studio.jobs / f".purge-{blocked}").mkdir()

    body = studio.purge()

    assert _jobs(body["purged_entries"]) == [latest, oldest]
    assert _jobs(body["retained_entries"]) == [newest, blocked]
    assert body["not_purged"] == [
        {
            "job_id": blocked,
            "message": "Studio job has a pending purge requiring recovery.",
            "reason": "refused",
        }
    ]
    assert (studio.jobs / blocked).is_dir()
    assert not (studio.jobs / oldest).exists()
    studio.authority.join()


def test_a_requester_whom_the_storage_service_denies_purges_nothing(studio: Studio) -> None:
    """The service checks the role itself, and its denial is no file operation."""
    with request_on("/api/studio/jobs", "GET"):
        records = studio.manager.list_records()
    viewer = Principal("viewer", frozenset({"studio.viewer"}))
    with delegated(viewer, method="POST", route=f"{ARCHIVE}/purge", request_id="trace-1"):
        result = purge_studio_audit_quarantine_archive_prune_candidates(
            records, purge_job=studio.manager.purge_terminal_record, retain_latest=1
        )

    assert result.purged_entries == ()
    assert [left.reason for left in result.not_purged] == ["failed", "not_tried", "not_tried"]
    assert result.not_purged[0].message.startswith("An unexpected error came up during its removal")
    assert all((studio.jobs / job_id).is_dir() for job_id in studio.archives)
    studio.authority.join()


def test_an_archive_whose_files_stay_behind_is_not_called_retained(studio: Studio) -> None:
    """The service has deleted the record when it finds another folder than it had noted."""
    oldest, broken, latest, newest = studio.archives
    note_another_folder(studio.jobs / "job_ledger.sqlite3", broken)

    body = studio.purge()

    assert _jobs(body["purged_entries"]) == [latest]
    assert _jobs(body["retained_entries"]) == [newest, oldest]
    assert body["not_purged"] == [
        {
            "job_id": broken,
            "message": "Its record is gone, but the removal of its files did not finish. "
            "The list of pending purges names it.",
            "reason": "failed",
        },
        {"job_id": oldest, "message": STOPPED, "reason": "not_tried"},
    ]
    with request_on("/api/studio/jobs/purges", "GET"):
        pending = studio.manager.purge_snapshot().purges
    assert [(purge.job_id, purge.phase) for purge in pending] == [(broken, "ambiguous")]
    assert (studio.jobs / f".purge-{broken}" / "evidence").is_dir()
    studio.authority.join()


def _lock(studio: Studio, job_id: str) -> tuple[type[BaseException], ...]:
    """Take the service's right to delete below one folder of the archive."""
    (studio.jobs / job_id / "evidence").chmod(0o500)
    return (PermissionError,)


def _lose_the_reply(studio: Studio, job_id: str) -> tuple[type[BaseException], ...]:
    """End the connection of one purge after the service has carried it out."""

    def losing(name: str) -> None:
        """Drop the reply of the second purge, which is the one of ``job_id``."""
        if name == "purge" and studio.authority.seen.count("purge") == 1:
            studio.authority.lose["purge"] = 1

    studio.authority.arriving = losing
    return ()


@pytest.mark.parametrize(
    ("break_service", "gone"), [(_lock, False), (_lose_the_reply, True)], ids=["disk", "reply"]
)
def test_an_error_at_the_storage_service_stops_the_purge(
    studio: Studio,
    break_service: Callable[[Studio, str], tuple[type[BaseException], ...]],
    gone: bool,
) -> None:
    """The answer names what went before the error, the archive with it and the one after it.

    Parameters
    ----------
    studio : Studio
        The Studio with its four archives.
    break_service : Callable[[Studio, str], tuple[type[BaseException], ...]]
        Makes the service fail at one archive and returns the errors it then has.
    gone : bool
        Whether the archive with the error is gone in whole.
    """
    oldest, broken, latest, newest = studio.archives
    errors = break_service(studio, broken)

    body = studio.purge()

    assert _jobs(body["purged_entries"]) == [latest]
    assert _jobs(body["retained_entries"]) == [newest, oldest]
    assert body["not_purged"] == [
        {
            "job_id": broken,
            "message": "The storage service did not answer during its removal, so it can be gone "
            "in whole or in part. The log of Studio has the error.",
            "reason": "failed",
        },
        {"job_id": oldest, "message": STOPPED, "reason": "not_tried"},
    ]
    staged = studio.jobs / f".purge-{broken}"
    assert staged.exists() is not gone
    assert not (studio.jobs / broken).exists()
    assert (studio.jobs / oldest).is_dir()
    if not gone:
        (staged / "evidence").chmod(0o700)
    studio.authority.join(expected=errors)


def _answer_late(studio: Studio, late: threading.Event) -> tuple[type[BaseException], ...]:
    """Let the service take up the second purge only when ``late`` is set."""

    def slow(name: str) -> None:
        """Hold the second purge back."""
        if name == "purge" and studio.authority.seen.count("purge") == 1:
            assert late.wait(time_limit(60.0))

    studio.authority.arriving = slow
    return (BrokenPipeError,)


def _end(studio: Studio, late: threading.Event) -> tuple[type[BaseException], ...]:
    """End the service after it has taken the first purge."""

    def last(name: str) -> None:
        """Let nobody listen from now on."""
        if name == "purge":
            studio.ended.set()

    studio.authority.arriving = last
    return ()


@pytest.mark.parametrize("lose", [_answer_late, _end], ids=["late", "absent"])
def test_a_storage_service_that_is_lost_is_named_as_the_cause(
    studio: Studio,
    lose: Callable[[Studio, threading.Event], tuple[type[BaseException], ...]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A reply after the deadline, and a socket without a service, are no fault of the disk.

    Parameters
    ----------
    studio : Studio
        The Studio with its four archives.
    lose : Callable[[Studio, threading.Event], tuple[type[BaseException], ...]]
        Loses the service at the second purge and returns the errors it then has.
    caplog : pytest.LogCaptureFixture
        The log of the Studio.
    """
    oldest, broken, latest, newest = studio.archives
    late = threading.Event()
    errors = lose(studio, late)

    body = studio.purge()

    assert _jobs(body["purged_entries"]) == [latest]
    assert _jobs(body["retained_entries"]) == [newest, oldest]
    assert [(left["job_id"], left["reason"]) for left in body["not_purged"]] == [
        (broken, "failed"),
        (oldest, "not_tried"),
    ]
    assert body["not_purged"][0]["message"] == (
        "The storage service did not answer during its removal, so it can be gone in whole or in "
        "part. The log of Studio has the error."
    )
    assert (studio.jobs / broken).is_dir()
    assert broken in caplog.text
    late.set()
    studio.authority.join(expected=errors)
