# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Workspace review custody across backend restarts

"""Reopen authenticated review history over HTTP after a real Studio backend restart."""

from __future__ import annotations

import hashlib
import json
import secrets
import sys
from pathlib import Path

import httpx
import pytest

from tests.test_studio_graph_jobs_restart import server

WORKSPACE = "study"
REVISION_ONE = {"sourceMode": "model", "selectedModelName": "AdExNeuron"}
REVISION_TWO = {**REVISION_ONE, "selectedModelName": "LIFNeuron"}
COMMENTS = f"/api/project/{WORKSPACE}/comments"
REVISION_COMMENTS = f"/api/project/{WORKSPACE}/revisions/{{revision}}/comments"


@pytest.fixture
def accounts(tmp_path: Path) -> dict[str, httpx.Headers]:
    """Create isolated owner, unrelated editor and reviewer service accounts."""
    rows = []
    accounts = {}
    for principal, role in (
        ("owner", "studio.viewer"),
        ("other-editor", "studio.viewer"),
        ("reviewer", "studio.admin"),
    ):
        token = secrets.token_urlsafe(32)
        rows.append(
            {
                "principal_id": principal,
                "roles": [role],
                "token_sha256": hashlib.sha256(token.encode("utf-8")).hexdigest(),
            }
        )
        accounts[principal] = httpx.Headers({"Authorization": f"Bearer {token}"})
    identity = tmp_path / "identity.json"
    identity.touch(mode=0o600)
    identity.write_text(
        json.dumps({"schema_version": "sc-neurocore.studio.identity.v1", "service_accounts": rows}),
        encoding="utf-8",
    )
    return accounts


def save_revision(
    client: httpx.Client,
    owner: httpx.Headers,
    state: dict[str, str],
    parent_revision: int | None,
) -> None:
    """Save a real revision and verify the backend admitted the expected next version."""
    saved = client.post(
        "/api/project/save",
        headers=owner,
        json={"name": WORKSPACE, "state": state, "expected_revision": parent_revision},
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["revision"] == (parent_revision or 0) + 1


def test_authenticated_comments_and_replies_keep_their_revision_after_restart(
    tmp_path: Path, accounts: dict[str, httpx.Headers]
) -> None:
    """Recover both revisions, preserve authorship and refuse cross-revision replies."""
    identity = tmp_path / "identity.json"
    owner = accounts["owner"]
    reviewer = accounts["reviewer"]
    with server(tmp_path, "before", identity_file=identity) as (first, first_pid):
        absent_identity = first.get(COMMENTS)
        assert absent_identity.status_code == 401
        save_revision(first, owner, REVISION_ONE, None)
        original = first.post(
            REVISION_COMMENTS.format(revision=1),
            headers=owner,
            json={"body": "  Compare the adaptation trace.  "},
        )
        assert original.status_code == 200, original.text
        comment = original.json()
        assert comment["author"] == "owner"
        assert comment["body"] == "Compare the adaptation trace."
        save_revision(first, owner, REVISION_TWO, 1)

    with server(tmp_path, "after", identity_file=identity) as (second, second_pid):
        assert second_pid != first_pid
        for revision, expected_state in enumerate((REVISION_ONE, REVISION_TWO), start=1):
            project = second.get(
                f"/api/project/load/{WORKSPACE}", headers=owner, params={"revision": revision}
            )
            assert project.status_code == 200, project.text
            assert project.json()["state"] == expected_state
        history = second.get(COMMENTS, headers=reviewer)
        assert history.status_code == 200, history.text
        assert history.json()["comments"] == [{**comment, "revision_status": "matches"}]
        digest = hashlib.sha256(
            json.dumps(REVISION_ONE, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        ).hexdigest()
        assert comment["state_sha256"] == digest

        other = accounts["other-editor"]
        assert second.get(COMMENTS, headers=other).status_code == 404
        denied = second.post(
            REVISION_COMMENTS.format(revision=1), headers=other, json={"body": "Unrelated feedback"}
        )
        assert denied.status_code == 404
        reply = {"body": "Checked the trace.", "reply_to": comment["comment_id"]}
        wrong_revision = second.post(
            REVISION_COMMENTS.format(revision=2), headers=reviewer, json=reply
        )
        assert wrong_revision.status_code == 422, wrong_revision.text
        after_refusals = second.get(COMMENTS, headers=owner)
        assert after_refusals.status_code == 200
        assert after_refusals.json() == history.json()
        accepted = second.post(REVISION_COMMENTS.format(revision=1), headers=reviewer, json=reply)
        assert accepted.status_code == 200, accepted.text
        reply_record = accepted.json()
        assert reply_record["author"] == "reviewer"
        assert reply_record["revision"] == 1
        assert reply_record["state_sha256"] == digest
        assert reply_record["reply_to"] == comment["comment_id"]
        assert reply_record["comment_id"] != comment["comment_id"]
        reopened = second.get(COMMENTS, headers=owner, params={"revision": 1})
        assert reopened.status_code == 200
        assert reopened.json()["comments"] == [
            {**comment, "revision_status": "matches"},
            {**reply_record, "revision_status": "matches"},
        ]
        latest = second.get(COMMENTS, headers=owner, params={"revision": 2})
        assert latest.status_code == 200
        assert latest.json()["comments"] == []


def test_restarted_backend_preserves_unreadable_history_for_recovery(
    tmp_path: Path, accounts: dict[str, httpx.Headers]
) -> None:
    """Refuse a truncated review store and resume with the saved records restored."""
    from sc_neurocore.studio.workspace_review import REVIEW_FILE

    identity = tmp_path / "identity.json"
    owner = accounts["owner"]
    post = REVISION_COMMENTS.format(revision=1)
    with server(tmp_path, "before", identity_file=identity) as (first, first_pid):
        save_revision(first, owner, REVISION_ONE, None)
        saved = first.post(post, headers=owner, json={"body": "Keep the original decision."})
        assert saved.status_code == 200, saved.text
        original = saved.json()
    review_file = tmp_path / "projects" / WORKSPACE / REVIEW_FILE
    backup = review_file.read_bytes()
    truncated = backup[:-2]
    review_file.write_bytes(truncated)

    with server(tmp_path, "after", identity_file=identity) as (second, second_pid):
        assert second_pid != first_pid
        reply = {"body": "Continue the thread.", "reply_to": original["comment_id"]}
        for operation, endpoint, payload in (("GET", COMMENTS, None), ("POST", post, reply)):
            refused = second.request(operation, endpoint, headers=owner, json=payload)
            assert refused.status_code == 500
            assert refused.json()["detail"]["error"] == "workspace_review_damaged"
            assert review_file.read_bytes() == truncated
        review_file.write_bytes(backup)
        continued = second.post(post, headers=owner, json=reply)
        assert continued.status_code == 200, continued.text
        assert review_file.read_bytes().startswith(backup)
        reopened = second.get(COMMENTS, headers=owner)
        assert reopened.status_code == 200
        assert reopened.json()["comments"] == [
            {**original, "revision_status": "matches"},
            {**continued.json(), "revision_status": "matches"},
        ]


def test_restarted_backend_preserves_lf_delimited_review_records(
    tmp_path: Path, accounts: dict[str, httpx.Headers]
) -> None:
    """Read existing JSON records across Unicode whitespace and append after restart."""
    from sc_neurocore.studio.workspace_review import REVIEW_FILE

    identity = tmp_path / "identity.json"
    owner = accounts["owner"]
    post = REVISION_COMMENTS.format(revision=1)
    body = "Résumé de la révision.\nVérifier le délai."
    with server(tmp_path, "before", identity_file=identity) as (first, first_pid):
        save_revision(first, owner, REVISION_ONE, None)
        response = first.post(post, headers=owner, json={"body": body})
        assert response.status_code == 200, response.text
        saved = response.json()
        assert saved["body"] == body

    record_path = tmp_path / "projects" / WORKSPACE / REVIEW_FILE
    canonical = record_path.read_bytes()
    assert canonical.endswith(b"\n")
    assert json.loads(canonical) == saved
    # Model existing valid data using the interpreter's Unicode whitespace repertoire.
    whitespace = "".join(
        character for character in map(chr, range(sys.maxunicode + 1)) if character.isspace()
    )
    existing = {**saved, "body": "Résumé de la révision." + whitespace + "Vérifier le délai."}
    document = json.dumps(existing, ensure_ascii=False, sort_keys=True, separators=(", ", ":\r "))
    retained = document.encode("utf-8") + b"\r\n"
    assert json.loads(retained) == existing
    assert retained.count(b"\n") == 1
    record_path.write_bytes(retained)

    with server(tmp_path, "after", identity_file=identity) as (second, second_pid):
        assert second_pid != first_pid
        reopened = second.get(COMMENTS, headers=owner)
        assert reopened.status_code == 200, reopened.text
        assert reopened.json()["comments"] == [{**existing, "revision_status": "matches"}]
        reply = second.post(
            post, headers=owner, json={"body": "Délai vérifié.", "reply_to": saved["comment_id"]}
        )
        assert reply.status_code == 200, reply.text
        appended = reply.json()
        assert appended["body"] == "Délai vérifié."
        assert appended["reply_to"] == saved["comment_id"]
        history = second.get(COMMENTS, headers=owner)
        assert history.status_code == 200
        assert history.json()["comments"] == [
            {**existing, "revision_status": "matches"},
            {**appended, "revision_status": "matches"},
        ]
        after = record_path.read_bytes()
        assert after.startswith(retained)
        assert after[len(retained) :].count(b"\n") == 1
        assert json.loads(after[len(retained) :]) == appended
