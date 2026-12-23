# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — lifecycle documents of a release (ECMA-428 CLE)

"""Write the lifecycle documents of a release in the Common Lifecycle Enumeration (ECMA-428).

``SECURITY.md`` sets the support policy: only the latest release receives
security fixes, so every earlier release is out of support from the moment its
successor is released. A release states this for machines in one CLE 1.0.0
document per published package:

- a ``released`` event for the version, effective at the time of the release
  commit;
- when an earlier release exists, an ``endOfSupport`` event for every version
  below it, effective at the same moment, under a support definition that links
  to ``SECURITY.md``.

Events are ordered by ``id``, newest first, as the standard requires. The time
comes from the commit, so the same tag always yields the same documents.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
from importlib import import_module
import json
from pathlib import Path
import re
import sys

#: Every package a release publishes, as package URLs: two on PyPI, one crate.
PACKAGES = (
    "pkg:pypi/sc-neurocore",
    "pkg:pypi/sc-neurocore-engine",
    "pkg:cargo/sc_neurocore_engine",
)
CLE_SCHEMA = "https://tc54.org/schemas/cle/cle-1.0.0.schema.json"
SUPPORT_ID = "latest-release"
SUPPORT_POLICY = (
    "Only the latest release receives security fixes. Every earlier release is out of support "
    "from the moment its successor is released."
)
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
_REPOSITORY = re.compile(r"[A-Za-z0-9-]+/[A-Za-z0-9._-]+")


class LifecycleError(Exception):
    """The release cannot be described, or the document is not valid CLE."""


def _key(version: str) -> tuple[int, ...]:
    """Return the numeric order of a version, refusing anything but ``X.Y.Z``."""
    if _VERSION.fullmatch(version) is None:
        raise LifecycleError(f"version {version!r} is not X.Y.Z")
    return tuple(map(int, version.split(".")))


def has_earlier_release(version: str, tags: Sequence[str]) -> bool:
    """Tell whether a release tag names a version below this one.

    A ``version`` that is not ``X.Y.Z`` ends in a ``LifecycleError``.

    Parameters
    ----------
    version : str
        The released version, ``X.Y.Z``.
    tags : Sequence[str]
        Tags reachable from the release. Tags other than ``vX.Y.Z`` are ignored.

    Returns
    -------
    bool
        True when at least one earlier release exists.

    Examples
    --------
    >>> has_earlier_release("4.4.0", ["v4.3.0", "v4.4.0", "v3.9.0-stable"])
    True
    >>> has_earlier_release("4.4.0", ["v4.4.0", "v3.9.0-stable"])
    False
    """
    released = _key(version)
    return any(
        _key(tag[1:]) < released
        for tag in tags
        if tag.startswith("v") and _VERSION.fullmatch(tag[1:])
    )


def lifecycle_document(
    package: str, version: str, *, supersedes: bool, repository: str, moment: datetime
) -> dict[str, object]:
    """Return the CLE document of one package of a release.

    Parameters
    ----------
    package : str
        Package URL without a version, such as ``pkg:pypi/sc-neurocore``. Its
        type is also the scheme of the version range.
    version : str
        The released version, ``X.Y.Z``.
    supersedes : bool
        Whether earlier releases exist, whose support ends with this one.
    repository : str
        GitHub repository as ``owner/name``; its ``SECURITY.md`` at the release
        tag states the policy.
    moment : datetime
        Time of the release commit, with a time zone.

    Returns
    -------
    dict[str, object]
        The CLE 1.0.0 document.

    Raises
    ------
    LifecycleError
        If the version is not ``X.Y.Z``, the repository is not ``owner/name`` or
        the time has no zone.
    """
    _key(version)
    if _REPOSITORY.fullmatch(repository) is None:
        raise LifecycleError(f"repository {repository!r} is not owner/name")
    if moment.tzinfo is None:
        raise LifecycleError("the release time has no time zone")
    scheme = package.removeprefix("pkg:").split("/", 1)[0]
    when = moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    events: list[dict[str, object]] = [
        {"id": 1, "type": "released", "effective": when, "published": when, "version": version}
    ]
    if supersedes:
        events.insert(
            0,
            {
                "id": 2,
                "type": "endOfSupport",
                "effective": when,
                "published": when,
                "versions": [{"range": f"vers:{scheme}/<{version}"}],
                "supportId": SUPPORT_ID,
            },
        )
    return {
        "$schema": CLE_SCHEMA,
        "identifier": package,
        "updatedAt": when,
        "definitions": {
            "support": [
                {
                    "id": SUPPORT_ID,
                    "description": SUPPORT_POLICY,
                    "url": f"https://github.com/{repository}/blob/v{version}/SECURITY.md",
                }
            ]
        },
        "events": events,
    }


def validate(document: dict[str, object], schema: bytes, digest: str) -> None:
    """Refuse a document that the published schema does not accept.

    Parameters
    ----------
    document : dict[str, object]
        The CLE document.
    schema : bytes
        The JSON Schema file as downloaded.
    digest : str
        The SHA-256 the file must have.

    Raises
    ------
    LifecycleError
        If the schema file is not the reviewed one or the document breaks it.
    """
    found = hashlib.sha256(schema).hexdigest()
    if found != digest:
        raise LifecycleError(f"the schema has SHA-256 {found}, not the reviewed {digest}")
    jsonschema = import_module("jsonschema")
    checker = jsonschema.Draft202012Validator(
        json.loads(schema), format_checker=jsonschema.FormatChecker()
    )
    problems = sorted(error.message for error in checker.iter_errors(document))
    if problems:
        raise LifecycleError(f"{document['identifier']} is not valid CLE: {'; '.join(problems)}")


def main(argv: Sequence[str] | None = None) -> int:
    """Write one lifecycle document per package and return the exit status.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        Command line arguments, or ``None`` for those of the process.

    Returns
    -------
    int
        0 when every document was written, 1 when the release was refused.
    """
    parser = argparse.ArgumentParser(description="Write the CLE documents of a release.")
    parser.add_argument("--version", required=True, help="released version, X.Y.Z")
    parser.add_argument("--tags", type=Path, required=True, help="file with one tag per line")
    parser.add_argument("--repository", required=True, help="GitHub repository, owner/name")
    parser.add_argument("--time", required=True, help="ISO 8601 time of the release commit")
    parser.add_argument("--schema", type=Path, required=True, help="downloaded CLE 1.0.0 schema")
    parser.add_argument("--schema-sha256", required=True, help="digest the schema must have")
    parser.add_argument("--output", type=Path, required=True, help="directory of the documents")
    options = parser.parse_args(argv)
    try:
        tags = options.tags.read_text(encoding="utf-8").split()
        supersedes = has_earlier_release(options.version, tags)
        schema = options.schema.read_bytes()
        documents = {}
        for package in PACKAGES:
            document = lifecycle_document(
                package,
                options.version,
                supersedes=supersedes,
                repository=options.repository,
                moment=datetime.fromisoformat(options.time),
            )
            validate(document, schema, options.schema_sha256)
            name = package.removeprefix("pkg:").replace("/", "-")
            documents[f"{name}-{options.version}-cle.json"] = document
    except (OSError, ValueError, LifecycleError) as error:
        print(f"release-lifecycle: refused: {error}", file=sys.stderr)
        return 1
    options.output.mkdir(parents=True, exist_ok=True)
    for file_name, document in documents.items():
        (options.output / file_name).write_text(
            json.dumps(document, indent=2) + "\n", encoding="utf-8"
        )
        print(f"release-lifecycle: wrote {options.output / file_name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
