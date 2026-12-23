# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lifecycle documents of a release tests

"""The lifecycle documents: their events, their refusals, and the packages they must cover."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tomllib

import pytest

from tools.release_lifecycle import (
    CLE_SCHEMA,
    PACKAGES,
    SUPPORT_ID,
    SUPPORT_POLICY,
    LifecycleError,
    has_earlier_release,
    lifecycle_document,
    main,
    validate,
)

ROOT = Path(__file__).resolve().parents[2]
MOMENT = datetime(2026, 12, 22, 3, 4, 5, tzinfo=timezone(timedelta(hours=1)))
WHEN = "2026-12-22T02:04:05Z"
#: A small schema with the fields the tests vary; the workflow uses the published one.
SCHEMA = json.dumps(
    {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "required": ["identifier", "updatedAt", "events"],
        "properties": {
            "updatedAt": {"type": "string", "format": "date-time"},
            "events": {"type": "array", "minItems": 1},
        },
    }
).encode()
DIGEST = hashlib.sha256(SCHEMA).hexdigest()


def test_a_later_release_ends_support_for_everything_below_it() -> None:
    """The document lists the end of support first, then the release, both at the commit time."""
    document = lifecycle_document(
        "pkg:pypi/sc-neurocore",
        "4.4.0",
        supersedes=True,
        repository="anulum/sc-neurocore",
        moment=MOMENT,
    )
    assert document == {
        "$schema": CLE_SCHEMA,
        "identifier": "pkg:pypi/sc-neurocore",
        "updatedAt": WHEN,
        "definitions": {
            "support": [
                {
                    "id": SUPPORT_ID,
                    "description": SUPPORT_POLICY,
                    "url": "https://github.com/anulum/sc-neurocore/blob/v4.4.0/SECURITY.md",
                }
            ]
        },
        "events": [
            {
                "id": 2,
                "type": "endOfSupport",
                "effective": WHEN,
                "published": WHEN,
                "versions": [{"range": "vers:pypi/<4.4.0"}],
                "supportId": SUPPORT_ID,
            },
            {
                "id": 1,
                "type": "released",
                "effective": WHEN,
                "published": WHEN,
                "version": "4.4.0",
            },
        ],
    }


def test_the_first_release_only_records_its_release() -> None:
    """Without an earlier release there is no support to end."""
    document = lifecycle_document(
        "pkg:cargo/sc_neurocore_engine",
        "1.0.0",
        supersedes=False,
        repository="anulum/sc-neurocore",
        moment=MOMENT,
    )
    events = document["events"]
    assert isinstance(events, list)
    assert [event["type"] for event in events] == ["released"]


@pytest.mark.parametrize(
    ("tags", "expected"),
    [
        (["v4.3.0", "v4.4.0"], True),
        (["v4.4.0", "v4.10.0"], False),
        (["v3.9.0-stable", "nightly", "4.3.0"], False),
        ([], False),
    ],
    ids=["one-below", "numeric-order", "not-release-tags", "no-tags"],
)
def test_only_release_tags_below_the_version_count(tags: list[str], expected: bool) -> None:
    """Versions compare by number, and other tags are ignored."""
    assert has_earlier_release("4.4.0", tags) is expected


@pytest.mark.parametrize(
    ("version", "repository", "moment", "message"),
    [
        ("4.4", "anulum/sc-neurocore", MOMENT, "is not X.Y.Z"),
        ("4.4.0rc1", "anulum/sc-neurocore", MOMENT, "is not X.Y.Z"),
        ("4.4.0", "sc-neurocore", MOMENT, "is not owner/name"),
        ("4.4.0", "anulum/sc-neurocore", MOMENT.replace(tzinfo=None), "has no time zone"),
    ],
)
def test_a_release_that_cannot_be_described_is_refused(
    version: str, repository: str, moment: datetime, message: str
) -> None:
    """A malformed version, repository or time yields no document."""
    with pytest.raises(LifecycleError, match=message):
        lifecycle_document(
            "pkg:pypi/sc-neurocore",
            version,
            supersedes=True,
            repository=repository,
            moment=moment,
        )


def test_validation_needs_the_reviewed_schema_and_a_document_it_accepts() -> None:
    """Another schema file and a document that breaks the schema are both refused."""
    document: dict[str, object] = {"identifier": "pkg:pypi/x", "updatedAt": WHEN, "events": [1]}
    validate(document, SCHEMA, DIGEST)
    with pytest.raises(LifecycleError, match="not the reviewed"):
        validate(document, SCHEMA + b" ", DIGEST)
    with pytest.raises(LifecycleError, match="pkg:pypi/x is not valid CLE"):
        validate({**document, "events": []}, SCHEMA, DIGEST)


def _arguments(folder: Path, **changes: str) -> list[str]:
    """Write the tag list and the schema into ``folder`` and return a full command line."""
    (folder / "tags").write_text("v4.3.0\nv4.4.0\n", encoding="utf-8")
    (folder / "schema.json").write_bytes(SCHEMA)
    values = {
        "version": "4.4.0",
        "tags": str(folder / "tags"),
        "repository": "anulum/sc-neurocore",
        "time": MOMENT.isoformat(),
        "schema": str(folder / "schema.json"),
        "schema-sha256": DIGEST,
        "output": str(folder / "out"),
        **{name.replace("_", "-"): value for name, value in changes.items()},
    }
    return [part for name, value in values.items() for part in (f"--{name}", value)]


def test_the_command_writes_one_document_per_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Every published package gets its own file, named after the package and the version."""
    assert main(_arguments(tmp_path)) == 0
    written = {path.name: json.loads(path.read_text("utf-8")) for path in tmp_path.glob("out/*")}
    assert {name: document["identifier"] for name, document in written.items()} == {
        "pypi-sc-neurocore-4.4.0-cle.json": "pkg:pypi/sc-neurocore",
        "pypi-sc-neurocore-engine-4.4.0-cle.json": "pkg:pypi/sc-neurocore-engine",
        "cargo-sc_neurocore_engine-4.4.0-cle.json": "pkg:cargo/sc_neurocore_engine",
    }
    assert capsys.readouterr().out.count("wrote") == len(PACKAGES)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"version": "4.4"}, "is not X.Y.Z"),
        ({"time": "yesterday"}, "Invalid isoformat"),
        ({"schema_sha256": "0" * 64}, "not the reviewed"),
        ({"tags": "/nonexistent/tags"}, "No such file"),
    ],
)
def test_the_command_refuses_bad_input_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], changes: dict[str, str], message: str
) -> None:
    """A refusal ends the release step and leaves no partial set of documents."""
    assert main(_arguments(tmp_path, **changes)) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_the_release_workflow_runs_the_tool_by_path(tmp_path: Path) -> None:
    """The file works as a script, as the release build calls it."""
    done = subprocess.run(
        [sys.executable, str(ROOT / "tools/release_lifecycle.py"), *_arguments(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert len(list((tmp_path / "out").iterdir())) == len(PACKAGES)


def test_the_documents_cover_every_package_the_repository_publishes() -> None:
    """A renamed or added distribution must not leave the release without its document."""

    def project(path: str, table: str) -> str:
        return str(tomllib.loads((ROOT / path).read_text("utf-8"))[table]["name"])

    assert set(PACKAGES) == {
        f"pkg:pypi/{project('pyproject.toml', 'project')}",
        f"pkg:pypi/{project('bridge/pyproject.toml', 'project').replace('_', '-')}",
        f"pkg:cargo/{project('engine/Cargo.toml', 'package')}",
    }


def test_the_support_policy_is_the_one_the_security_page_states() -> None:
    """The page marks one release line as supported and names it as the only one with fixes."""
    page = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    assert page.count(":white_check_mark:") == 1
    assert "patch receives security fixes" in page
