# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — Tests that a project value arrives unchanged or is refused by its place

"""A project value arrives as it is, or the request is refused and says where the value lies.

JSON has no infinity. A stored ``1e400`` was read as infinity and answered as ``null``, and an
export that was imported again kept the ``null``. A state nested too deeply was saved with a
sound answer and could then never be opened. These cases store such values as a hand edit or
an earlier writer leaves them, and send them as a client can.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from starlette.testclient import TestClient

from sc_neurocore.studio.workspace_portability import (
    MAX_QUOTED_PLACE,
    WorkspaceValueNotPortable,
    require_portable,
)
from sc_neurocore.studio.workspace_store import WorkspaceStore
from tests.test_studio_workspace_listing import client as client
from tests.test_studio_workspace_listing import root as root

_NUMBER = "a number that JSON cannot express"
_TEXT = "text that is not valid Unicode"
#: Objects in each other that a state may hold: an answer carries 255 levels, and two of them
#: are the revision and its state.
_DEEPEST = 253


def _nested(levels: int) -> str:
    """Write a state in which that many objects enclose a number."""
    return '{"a":' * levels + "1" + "}" * levels


_VALUES = [
    pytest.param('{"gain": 1e400}', "state.gain", _NUMBER, id="beyond-a-float"),
    pytest.param('{"gain": -Infinity}', "state.gain", _NUMBER, id="infinite"),
    pytest.param('{"a": [{"b": [1, NaN]}]}', "state.a[0].b[1]", _NUMBER, id="not-a-number"),
    pytest.param('{"note": "\\ud800"}', "state.note", _TEXT, id="text"),
    pytest.param(
        '{"\\ud800": 1}',
        "state.\\ud800",
        "a field name that is not valid Unicode",
        id="field-name",
    ),
    pytest.param(
        _nested(_DEEPEST + 1),
        "state" + ".a" * 57 + ".…",
        "data nested more than 255 levels deep",
        id="deep",
    ),
    pytest.param(
        _nested(20_000),
        "state" + ".a" * 57 + ".…",
        "data nested more than 255 levels deep",
        id="very-deep",
    ),
]


def _refusal(field: str, fault: str) -> dict[str, object]:
    """Return the answer that names one value."""
    return {
        "error": "workspace_value_not_portable",
        "field": field,
        "reason": f"{field} holds {fault}. It would not arrive unchanged, so nothing was opened, "
        "copied or saved.",
    }


def _post(client: TestClient, path: str, body: str) -> Any:
    """Send JSON text that a Python client could not write."""
    return client.post(path, content=body, headers={"content-type": "application/json"})


def _stored(root: Path) -> dict[Path, bytes]:
    """Return the project files of the root by their path."""
    return {path: path.read_bytes() for path in root.rglob("*.json") if path.is_file()}


@pytest.mark.parametrize(("state", "field", "fault"), _VALUES)
def test_a_stored_value_that_would_be_lost_is_named_and_kept(
    client: TestClient, root: Path, state: str, field: str, fault: str
) -> None:
    """Keep both files and return a digest only for the state that can be opened.

    Parameters
    ----------
    client : TestClient
        Studio serving the project directory.
    root : Path
        Directory holding two saves of the same project.
    state : str
        JSON text to put in the second revision on disk.
    field : str
        Location the reader should name in its refusal.
    fault : str
        Reason that the state cannot be opened, exported or copied.
    """
    store = WorkspaceStore(root=root)
    first = store.save("demo", {"note": "sound"}, expected_revision=None)
    store.save("demo", {"note": "replaced"}, expected_revision=1)
    path = root / "demo" / "revisions" / "2.json"
    text = path.read_text(encoding="utf-8").replace('{\n    "note": "replaced"\n  }', state)
    assert state in text
    path.write_text(text, encoding="utf-8")
    before = _stored(root)

    answers = [
        client.get("/api/project/load/demo"),
        client.get("/api/project/load/demo?revision=2"),
        client.get("/api/project/demo/export"),
        client.post("/api/project/demo/fork", json={"new_name": "copy"}),
        client.post(
            "/api/project/demo/branch-refused-edit", json={"state": {}, "base_revision": 2}
        ),
    ]

    assert [answer.status_code for answer in answers] == [422] * len(answers)
    assert [answer.json()["detail"] for answer in answers] == [_refusal(field, fault)] * len(
        answers
    )
    history = client.get("/api/project/demo/revisions").json()["revisions"]
    assert first.state_sha256 is not None
    assert [(entry["revision"], entry["state_sha256"]) for entry in history] == [
        (1, first.state_sha256),
        (2, None),
    ]
    assert client.get("/api/project/load/demo?revision=1").json()["state"] == {"note": "sound"}
    assert _stored(root) == before


@pytest.mark.parametrize(("state", "field", "fault"), _VALUES)
def test_a_value_that_would_be_lost_is_not_saved_or_imported(
    client: TestClient, root: Path, state: str, field: str, fault: str
) -> None:
    """Refuse it on every way into the store, before anything is written."""
    WorkspaceStore(root=root).save("demo", {"note": "sound"}, expected_revision=None)
    before = _stored(root)

    answers = [
        _post(client, "/api/project/save", f'{{"name": "new", "state": {state}}}'),
        _post(
            client,
            "/api/project/save",
            f'{{"name": "demo", "state": {state}, "expected_revision": 1}}',
        ),
        _post(
            client, "/api/project/import", f'{{"name": "new", "document": {{"state": {state}}}}}'
        ),
        _post(
            client,
            "/api/project/demo/branch-refused-edit",
            f'{{"state": {state}, "base_revision": 1}}',
        ),
    ]

    assert [answer.status_code for answer in answers] == [422] * len(answers)
    assert [answer.json()["detail"] for answer in answers] == [_refusal(field, fault)] * len(
        answers
    )
    assert _stored(root) == before
    assert not (root / "new").exists()


@pytest.mark.parametrize("innermost", ["1", "[]", "{}"], ids=["number", "list", "object"])
def test_the_deepest_state_that_is_saved_can_be_opened_and_moved(
    client: TestClient, innermost: str
) -> None:
    """Carry a state at the last allowed level through history, export and import.

    Parameters
    ----------
    client : TestClient
        Studio serving both the saved project and the imported copy.
    innermost : str
        JSON text of the number or empty container at the deepest level.
    """
    state = '{"a":' * _DEEPEST + innermost + "}" * _DEEPEST

    saved = _post(client, "/api/project/save", f'{{"name": "deep", "state": {state}}}')

    assert saved.status_code == 200, saved.text
    history = client.get("/api/project/deep/revisions").json()["revisions"]
    assert saved.json()["state_sha256"] is not None
    assert [entry["state_sha256"] for entry in history] == [saved.json()["state_sha256"]]
    loaded = client.get("/api/project/load/deep")
    exported = client.get("/api/project/deep/export")
    assert (loaded.status_code, exported.status_code) == (200, 200)
    assert loaded.json()["state"] == exported.json()["state"] == json.loads(state)
    imported = client.post(
        "/api/project/import", json={"name": "moved", "document": exported.json()}
    )
    assert imported.status_code == 200, imported.text
    assert client.get("/api/project/load/moved").json()["state"] == json.loads(state)


def test_recovering_an_old_project_does_not_select_an_unopenable_revision(
    client: TestClient, root: Path
) -> None:
    """Keep the stored files when a matching legacy copy cannot be opened.

    Parameters
    ----------
    client : TestClient
        Studio serving the project directory.
    root : Path
        Directory with the pre-revision file and its interrupted adoption.
    """
    root.mkdir(parents=True, exist_ok=True)
    flat = root / "old.json"
    flat.write_text('{"saved_at": 1.0, "state": {"a": 1}}', encoding="utf-8")
    assert WorkspaceStore(root=root).adopt_legacy("old")
    revision = root / "old" / "revisions" / "1.json"
    head = root / "old" / "head.json"
    head.unlink()
    for path in (flat, revision):
        data = json.loads(path.read_text(encoding="utf-8"))
        data["state"] = json.loads(_nested(_DEEPEST + 1))
        path.write_text(json.dumps(data), encoding="utf-8")
    before = _stored(root)

    assert not WorkspaceStore(root=root).adopt_legacy("old")
    history = client.get("/api/project/old/revisions").json()["revisions"]
    assert [(row["revision"], row["state_sha256"]) for row in history] == [(1, None)]
    assert _stored(root) == before


def test_a_project_file_from_before_revisions_is_not_adopted_with_a_lost_value(
    client: TestClient, root: Path
) -> None:
    """Name the value of an old file, which stays the only thing that is stored."""
    flat = root / "old.json"
    flat.parent.mkdir(parents=True, exist_ok=True)
    flat.write_text('{"name": "old", "saved_at": 1.0, "state": {"gain": NaN}}', encoding="utf-8")
    before = _stored(root)

    loaded = client.get("/api/project/load/old")

    assert (loaded.status_code, loaded.json()["detail"]) == (422, _refusal("state.gain", _NUMBER))
    assert (_stored(root), (root / "old").exists()) == (before, False)
    assert [entry["name"] for entry in client.get("/api/project/list").json()] == ["old"]


@pytest.mark.parametrize("saved_at", ["NaN", "1e400", '"\\ud800"'])
def test_an_unusable_save_time_does_not_keep_a_project_closed(
    client: TestClient, root: Path, saved_at: str
) -> None:
    """Open the revision and report no time, as the list and the history do."""
    WorkspaceStore(root=root, clock=lambda: 7.0).save("demo", {"a": 1}, expected_revision=None)
    path = root / "demo" / "revisions" / "1.json"
    text = path.read_text(encoding="utf-8")
    assert text.count('"saved_at": 7.0') == 1
    path.write_text(text.replace('"saved_at": 7.0', f'"saved_at": {saved_at}'), encoding="utf-8")

    loaded = client.get("/api/project/load/demo")

    assert (loaded.status_code, loaded.json()["state"]) == (200, {"a": 1})
    assert loaded.json()["saved_at"] is None


def test_other_fields_of_a_revision_are_checked_as_well(client: TestClient, root: Path) -> None:
    """Name a field beside the state that would be answered as empty."""
    WorkspaceStore(root=root).save("demo", {"a": 1}, expected_revision=None)
    path = root / "demo" / "revisions" / "1.json"
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace('"version": "0.3.0"', '"version": NaN'), encoding="utf-8")

    loaded = client.get("/api/project/load/demo")

    assert (loaded.status_code, loaded.json()["detail"]) == (422, _refusal("version", _NUMBER))


def test_a_long_place_is_shortened() -> None:
    """Quote the start of a place that is longer than a sentence can hold."""
    exact = "k" * MAX_QUOTED_PLACE
    for name, quoted in ((exact, exact), (exact + "k", exact + "…")):
        with pytest.raises(WorkspaceValueNotPortable) as refused:
            require_portable({name: float("nan")})
        assert refused.value.field == quoted


_JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text() | st.just("\ud800"),
    lambda inner: st.lists(inner, max_size=4) | st.dictionaries(st.text(), inner, max_size=4),
    max_leaves=20,
)


@settings(max_examples=200, deadline=None)
@given(state=st.dictionaries(st.text() | st.just("\ud800"), _JSON, max_size=4))
def test_the_check_refuses_exactly_what_strict_json_cannot_write(state: dict[str, Any]) -> None:
    """Agree with the encoder of the standard library on every small state."""
    try:
        json.dumps(state, allow_nan=False, ensure_ascii=False).encode("utf-8")
        writable = True
    except ValueError:
        writable = False

    try:
        require_portable({"state": state})
        accepted = True
    except WorkspaceValueNotPortable:
        accepted = False

    assert accepted is writable
