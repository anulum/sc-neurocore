# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — purge of the audit quarantine archives that were reviewed

"""A purge removes the reviewed prune candidates and names what it left alone."""

from __future__ import annotations

from collections.abc import Callable, Iterator
import json
import sqlite3
from pathlib import Path
from typing import cast

from fastapi import FastAPI
import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.app import create_app
from sc_neurocore.studio.platform import (
    STUDIO_AUDIT_QUARANTINE_ARCHIVE_KIND,
    STUDIO_AUDIT_QUARANTINE_ARCHIVE_OWNER,
    STUDIO_AUDIT_QUARANTINE_ARCHIVE_PURGE_SCHEMA_VERSION,
    StudioJobContext,
    StudioJobManager,
    StudioRuntimeSettings,
    purge_studio_audit_quarantine_archive_prune_candidates,
    write_studio_audit_quarantine_archive,
)
from tests.studio_audit_quarantine_support import _quarantine_export_payload
from tools.host_limits import time_limit

PURGE = "/api/studio/audit/quarantine/archive/purge"


@pytest.fixture
def app(tmp_path: Path) -> Iterator[FastAPI]:
    """Build a Studio with its own job directory and close its job manager afterwards."""
    studio = create_app(StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs")))
    yield studio
    _manager(studio).close()


@pytest.fixture
def client(app: FastAPI) -> TestClient:
    """Return a client of the local operator."""
    return TestClient(app, base_url="http://127.0.0.1", headers={"sec-fetch-site": "none"})


def _manager(app: FastAPI) -> StudioJobManager:
    """Return the job manager of the Studio."""
    return cast(StudioJobManager, app.state.studio_job_manager)


def _archive(manager: StudioJobManager) -> str:
    """Write one more archive as a job of the archive owner and return its job id."""

    def task(context: StudioJobContext) -> dict[str, object]:
        """Write the archive as the archive job does."""
        written = write_studio_audit_quarantine_archive(
            context, quarantine_export=_quarantine_export_payload()
        )
        return cast(dict[str, object], written.to_public_dict())

    submitted = manager.submit(
        kind=STUDIO_AUDIT_QUARANTINE_ARCHIVE_KIND,
        owner=STUDIO_AUDIT_QUARANTINE_ARCHIVE_OWNER,
        request_id=None,
        task=task,
    )
    assert manager.wait(submitted.job_id, time_limit(300)).status == "completed"
    return submitted.job_id


def note_another_folder(ledger_path: Path, job_id: str) -> None:
    """Let the ledger note another folder for one purge as soon as it has deleted the record.

    The purge then finds a folder at its place that is not the noted one, as after an exchange.
    """
    ledger = sqlite3.connect(ledger_path)
    ledger.execute(
        "CREATE TRIGGER exchange AFTER UPDATE OF state ON job_purges "
        f"WHEN NEW.state = 'committed' AND NEW.job_id = '{job_id}' "
        "BEGIN UPDATE job_purges SET inode = inode + 1 WHERE job_id = NEW.job_id; END"
    )
    ledger.close()


def _ids(entries: list[dict[str, object]]) -> list[object]:
    """Return the job ids of the entries of an answer."""
    return [entry["job_id"] for entry in entries]


def _plan(client: TestClient, retain_latest: int) -> dict[str, list[object]]:
    """Return the job ids of the plan an operator reviews, by disposition."""
    route = "/api/studio/audit/quarantine/archive/retention"
    entries = client.get(route, params={"retain_latest": retain_latest}).json()["entries"]
    return {
        disposition: _ids([entry for entry in entries if entry["disposition"] == disposition])
        for disposition in ("retain", "prune_candidate")
    }


def test_a_purge_removes_every_reviewed_candidate(
    app: FastAPI, client: TestClient, tmp_path: Path
) -> None:
    """A script that keeps the newest archives sends the candidates of the plan it read."""
    first, second, newest = (_archive(_manager(app)) for _ in range(3))

    request = {"retain_latest": 1, "reviewed_job_ids": _plan(client, 1)["prune_candidate"]}
    body = client.post(PURGE, json=request).json()

    assert body["schema_version"] == STUDIO_AUDIT_QUARANTINE_ARCHIVE_PURGE_SCHEMA_VERSION
    assert _ids(body["purged_entries"]) == [second, first]
    assert _ids(body["retained_entries"]) == [newest]
    assert (body["purged_archive_count"], body["retained_archive_count"]) == (2, 1)
    assert (body["not_purged"], body["skipped_record_count"]) == ([], 0)
    assert [record.job_id for record in _manager(app).list_records()] == [newest]
    assert not (tmp_path / "jobs" / first).exists()
    assert str(tmp_path) not in json.dumps(body)


def test_an_archive_that_was_shown_as_retained_survives_the_purge(
    app: FastAPI, client: TestClient
) -> None:
    """An archive written after the review must not cost another one its life."""
    old, kept = _archive(_manager(app)), _archive(_manager(app))
    reviewed = _plan(client, 1)
    assert reviewed == {"retain": [kept], "prune_candidate": [old]}
    late = _archive(_manager(app))

    request = {"retain_latest": 1, "reviewed_job_ids": reviewed["prune_candidate"]}
    body = client.post(PURGE, json=request).json()

    assert _ids(body["purged_entries"]) == [old]
    assert [(e["job_id"], e["disposition"]) for e in body["retained_entries"]] == [
        (late, "retain"),
        (kept, "prune_candidate"),
    ]
    assert body["not_purged"] == []
    assert _plan(client, 1) == {"retain": [late], "prune_candidate": [kept]}


def test_a_reviewed_archive_that_is_kept_or_gone_is_named(app: FastAPI, client: TestClient) -> None:
    """A second operator removed one candidate, and this one asks to keep more."""
    gone, old, kept = (_archive(_manager(app)) for _ in range(3))
    _manager(app).purge_terminal_record(gone)

    request = {"retain_latest": 1, "reviewed_job_ids": [gone, kept, old, gone]}
    body = client.post(PURGE, json=request).json()

    assert _ids(body["purged_entries"]) == [old]
    assert _ids(body["retained_entries"]) == [kept]
    assert body["not_purged"] == [
        {
            "job_id": kept,
            "message": "It is among the newest 1 archives.",
            "reason": "retained",
        },
        {"job_id": gone, "message": "There is no such archive.", "reason": "missing"},
    ]


def test_a_job_of_another_owner_is_no_archive(app: FastAPI, client: TestClient) -> None:
    """A review cannot name a job that the retention plan does not know."""
    manager = _manager(app)
    other = manager.submit(
        kind="evidence", owner="studio-evidence", request_id=None, task=lambda context: {}
    )
    assert manager.wait(other.job_id, time_limit(300)).status == "completed"

    body = client.post(PURGE, json={"reviewed_job_ids": [other.job_id]}).json()

    assert [(entry["job_id"], entry["reason"]) for entry in body["not_purged"]] == [
        (other.job_id, "missing")
    ]
    assert manager.record(other.job_id).status == "completed"


def test_a_refused_archive_does_not_end_the_purge(
    app: FastAPI, client: TestClient, tmp_path: Path
) -> None:
    """The others go, and the answer says which one stays and why."""
    first, blocked, _newest = (_archive(_manager(app)) for _ in range(3))
    (tmp_path / "jobs" / f".purge-{blocked}").mkdir()

    request = {"retain_latest": 1, "reviewed_job_ids": [first, blocked]}
    response = client.post(PURGE, json=request)

    assert response.status_code == 200, response.text
    body = response.json()
    assert _ids(body["purged_entries"]) == [first]
    assert blocked in _ids(body["retained_entries"])
    assert body["not_purged"] == [
        {
            "job_id": blocked,
            "message": "Studio job has a pending purge requiring recovery.",
            "reason": "refused",
        }
    ]
    assert _manager(app).record(blocked).status == "completed"


@pytest.fixture
def unremovable(app: FastAPI, tmp_path: Path) -> Iterator[Callable[[str], Path]]:
    """Return a function that takes the right to delete below one folder of an archive.

    The folders get the right back afterwards, so that the temporary directory can go.
    """
    locked: list[Path] = []

    def lock(job_id: str) -> Path:
        """Take the right away and return where a purge moves the folder."""
        (tmp_path / "jobs" / job_id / "evidence").chmod(0o500)
        staged = tmp_path / "jobs" / f".purge-{job_id}"
        locked.append(staged / "evidence")
        return staged

    yield lock
    for folder in locked:
        if folder.exists():
            folder.chmod(0o700)


def test_an_error_stops_the_purge_and_the_answer_still_says_what_is_gone(
    app: FastAPI,
    client: TestClient,
    tmp_path: Path,
    unremovable: Callable[[str], Path],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The file system refuses in the middle of four archives."""
    untried, broken, first, newest = (_archive(_manager(app)) for _ in range(4))
    staged = unremovable(broken)

    request = {"retain_latest": 1, "reviewed_job_ids": [untried, broken, first]}
    response = client.post(PURGE, json=request)

    assert response.status_code == 200, response.text
    body = response.json()
    assert _ids(body["purged_entries"]) == [first]
    assert _ids(body["retained_entries"]) == [newest, untried]
    assert body["not_purged"] == [
        {
            "job_id": broken,
            "message": "The system refused a file operation during its removal, so it can be gone "
            "in whole or in part. The log of Studio has the error.",
            "reason": "failed",
        },
        {
            "job_id": untried,
            "message": "The purge had stopped before it came to this archive.",
            "reason": "not_tried",
        },
    ]
    assert str(tmp_path) not in response.text
    assert staged.is_dir()
    assert {record.job_id for record in _manager(app).list_records()} == {newest, untried}
    (logged,) = [record for record in caplog.records if broken in record.getMessage()]
    assert logged.exc_info and isinstance(logged.exc_info[1], PermissionError)


def test_the_text_of_an_unexpected_error_stays_in_the_log(
    app: FastAPI, client: TestClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The database refuses to delete one record, and nobody wrote its words for callers."""
    untried, broken, newest = (_archive(_manager(app)) for _ in range(3))
    ledger = sqlite3.connect(_manager(app).ledger_path)
    ledger.execute(
        f"CREATE TRIGGER keep BEFORE DELETE ON jobs WHEN OLD.job_id = '{broken}' "
        "BEGIN SELECT RAISE(ABORT, 'kept by the database'); END"
    )
    ledger.close()

    request = {"retain_latest": 1, "reviewed_job_ids": [untried, broken]}
    response = client.post(PURGE, json=request)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["purged_entries"] == []
    assert _ids(body["retained_entries"]) == [newest, untried]
    assert [(entry["job_id"], entry["reason"]) for entry in body["not_purged"]] == [
        (broken, "failed"),
        (untried, "not_tried"),
    ]
    assert body["not_purged"][0]["message"] == (
        "An unexpected error came up during its removal, so it can be gone in whole or in part. "
        "The log of Studio has the error."
    )
    assert "kept by the database" in caplog.text
    assert _manager(app).record(broken).status == "completed"
    assert (tmp_path / "jobs" / broken).is_dir()


def test_an_archive_whose_files_stay_behind_is_not_called_retained(
    app: FastAPI, client: TestClient, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The record goes, and then the folder is not the one that the purge had noted."""
    untried, broken, first, newest = (_archive(_manager(app)) for _ in range(4))
    note_another_folder(_manager(app).ledger_path, broken)

    request = {"retain_latest": 1, "reviewed_job_ids": [untried, broken, first]}
    body = client.post(PURGE, json=request).json()

    assert _ids(body["purged_entries"]) == [first]
    assert _ids(body["retained_entries"]) == [newest, untried]
    assert body["not_purged"] == [
        {
            "job_id": broken,
            "message": "Its record is gone, but the removal of its files did not finish. "
            "The list of pending purges names it.",
            "reason": "failed",
        },
        {
            "job_id": untried,
            "message": "The purge had stopped before it came to this archive.",
            "reason": "not_tried",
        },
    ]
    assert {record.job_id for record in _manager(app).list_records()} == {newest, untried}
    assert (tmp_path / "jobs" / f".purge-{broken}" / "evidence").is_dir()
    pending = client.get("/api/studio/jobs/purges").json()["purges"]
    assert [(purge["job_id"], purge["phase"]) for purge in pending] == [(broken, "ambiguous")]
    assert broken in caplog.text


def test_what_an_error_left_is_removed_at_the_next_start(
    app: FastAPI, client: TestClient, tmp_path: Path, unremovable: Callable[[str], Path]
) -> None:
    """The archive that was not tried can go at once, the rest of the failed one later."""
    untried, broken, newest = (_archive(_manager(app)) for _ in range(3))
    staged = unremovable(broken)
    request = {"retain_latest": 1, "reviewed_job_ids": [untried, broken]}
    client.post(PURGE, json=request)

    body = client.post(PURGE, json=request).json()

    assert _ids(body["purged_entries"]) == [untried]
    assert [(entry["job_id"], entry["reason"]) for entry in body["not_purged"]] == [
        (broken, "missing")
    ]
    assert staged.is_dir()
    _manager(app).close()
    settings = StudioRuntimeSettings(job_root_path=str(tmp_path / "jobs"))
    with pytest.raises(PermissionError):
        create_app(settings)
    (staged / "evidence").chmod(0o700)
    restarted = _manager(create_app(settings))
    try:
        assert not staged.exists()
        assert [record.job_id for record in restarted.list_records()] == [newest]
    finally:
        restarted.close()


def test_an_archive_that_disappears_during_the_purge_is_missing(app: FastAPI) -> None:
    """Two purges at once: the later one finds a candidate of its plan removed."""
    manager = _manager(app)
    first, second, newest = (_archive(manager) for _ in range(3))
    records = manager.list_records()
    manager.purge_terminal_record(second)

    result = purge_studio_audit_quarantine_archive_prune_candidates(
        records, purge_job=manager.purge_terminal_record, retain_latest=1
    )

    assert [entry.job_id for entry in result.purged_entries] == [first]
    assert [entry.job_id for entry in result.retained_entries] == [newest]
    assert [(archive.job_id, archive.reason) for archive in result.not_purged] == [
        (second, "missing")
    ]


@pytest.mark.parametrize(
    "review",
    [
        {},
        {"reviewed_job_ids": None},
        {"reviewed_job_ids": []},
        {"reviewed_job_ids": [""]},
        {"reviewed_job_ids": ["x" * 129]},
        {"reviewed_job_ids": ["sj"] * 1001},
        {"reviewed_job_ids": "sj"},
    ],
    ids=["absent", "null", "empty", "empty-id", "long-id", "too-many", "text"],
)
def test_a_request_without_a_usable_review_removes_nothing(
    app: FastAPI, client: TestClient, review: dict[str, object]
) -> None:
    """A request that does not say what was reviewed is refused before the plan is made."""
    old, newest = _archive(_manager(app)), _archive(_manager(app))

    response = client.post(PURGE, json={"retain_latest": 1, **review})

    assert response.status_code == 422
    assert {record.job_id for record in _manager(app).list_records()} == {old, newest}
