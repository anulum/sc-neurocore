# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — purge of the audit quarantine archives that were reviewed

"""A purge removes the reviewed prune candidates and names what it left alone."""

from __future__ import annotations

from collections.abc import Iterator
import json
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
    assert manager.wait(submitted.job_id, 30.0).status == "completed"
    return submitted.job_id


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
    assert manager.wait(other.job_id, 30.0).status == "completed"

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
