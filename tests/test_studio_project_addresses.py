# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that the address of a project means that project only

"""An address of a project means that project, whatever it is called.

``GET /api/project/load/{name}`` reads the project of that name. It also takes the addresses
at which a project called ``load`` would have its history, comments, datasets and export: they
were answered with the state of a project called ``revisions``, ``comments``, ``datasets`` or
``export``, or with HTTP 404.
"""

from __future__ import annotations

from itertools import combinations

import pytest
from starlette.testclient import TestClient

from sc_neurocore.studio.platform import build_default_studio_route_policy_registry
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root

_PARTS = ("comments", "datasets", "export", "revisions")


def _save(client: TestClient, name: str) -> str:
    """Store a project whose state says its name, and return its identity."""
    answer = client.post("/api/project/save", json={"name": name, "state": {"note": name}})
    assert answer.status_code == 200, answer.text
    identity = answer.json()["project_id"]
    assert isinstance(identity, str)
    return identity


def test_a_project_called_load_is_read_beside_projects_called_like_its_parts(
    client: TestClient,
) -> None:
    """Give its own history, comments, datasets and export, and no other project's state."""
    for name in ("load", *_PARTS):
        _save(client, name)
    posted = client.post("/api/project/load/revisions/1/comments", json={"body": "Why this gain?"})
    assert posted.status_code == 200, posted.text

    answers = {part: client.get(f"/api/projects/load/{part}") for part in _PARTS}

    assert {part: answer.status_code for part, answer in answers.items()} == dict.fromkeys(
        _PARTS, 200
    )
    history = answers["revisions"].json()
    assert history["name"] == "load"
    assert [entry["revision"] for entry in history["revisions"]] == [1]
    assert [entry["body"] for entry in answers["comments"].json()["comments"]] == ["Why this gain?"]
    assert answers["datasets"].json() == []
    copied = client.post(
        "/api/project/import", json={"name": "copy", "document": answers["export"].json()}
    )
    assert copied.status_code == 200, copied.text
    assert client.get("/api/project/load/copy").json()["state"] == {"note": "load"}
    # A client that opens a project of such a name keeps getting it at the address it knows.
    for part in _PARTS:
        assert client.get(f"/api/project/load/{part}").json()["state"] == {"note": part}


@pytest.mark.parametrize("part", _PARTS)
def test_the_addresses_before_answer_as_the_new_ones_do(client: TestClient, part: str) -> None:
    """Serve existing clients on, also in what is refused."""
    identity = _save(client, "study")

    for query, status in (
        ({}, 200),
        ({"project_id": identity}, 200),
        # Only these two compare the identity; the others name the project in their answer.
        ({"project_id": "0" * 32}, 409 if part in ("datasets", "export") else 200),
    ):
        now, before = (
            client.get(f"/api/{family}/study/{part}", params=query)
            for family in ("projects", "project")
        )
        assert (now.status_code, before.status_code) == (status, status), now.text
        contents = [answer.json() for answer in (now, before)]
        if part == "export" and status == 200:
            # Each document says when it was made.
            assert contents[0].pop("exported_at") <= contents[1].pop("exported_at")
        assert contents[0] == contents[1]

    absent = [client.get(f"/api/{family}/absent/{part}") for family in ("projects", "project")]
    assert [answer.status_code for answer in absent] == [404, 404]
    assert absent[0].json() == absent[1].json()


def test_no_address_below_projects_can_mean_two_things(client: TestClient) -> None:
    """Hold every address of the service to one meaning, except the four known ones."""
    paths = client.get("/openapi.json").json()["paths"]
    operations = sorted(
        (method, path)
        for path, methods in paths.items()
        for method in methods
        if path.startswith("/api/project")
    )

    def may_be_one_address(one: str, other: str) -> bool:
        """Tell whether some address has the form of both."""
        ours, theirs = one.split("/"), other.split("/")
        return len(ours) == len(theirs) and all(
            a == b or a.startswith("{") or b.startswith("{") for a, b in zip(ours, theirs)
        )

    shared = {
        (method, one, other)
        for (method, one), (method_of_other, other) in combinations(operations, 2)
        if method == method_of_other and may_be_one_address(one, other)
    }

    assert {("get", f"/api/projects/{{name}}/{part}") for part in _PARTS} <= set(operations)
    assert shared == {
        ("get", "/api/project/load/{name}", f"/api/project/{{name}}/{part}") for part in _PARTS
    }


def test_both_addresses_have_one_policy() -> None:
    """Ask for the same account, and write the same name in the audit log, at both."""
    policies = {
        (method, path): policy
        for method, path, policy in build_default_studio_route_policy_registry().policies()
    }

    for part in _PARTS:
        now = policies["GET", f"/api/projects/{{name}}/{part}"]
        assert now == policies["GET", f"/api/project/{{name}}/{part}"]
