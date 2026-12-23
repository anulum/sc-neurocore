# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# SC-NeuroCore — release payload comparison tests

"""The comparison of two release builds: its verdicts, its record and its exit status."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from tools.compare_release_payloads import main

NAMES = ("sample-1.0.0-py3-none-any.whl", "sample-1.0.0.tar.gz")


def _payload(folder: Path, contents: dict[str, bytes]) -> Path:
    """Write files into a new directory."""
    folder.mkdir()
    for name, content in contents.items():
        (folder / name).write_bytes(content)
    return folder


@pytest.mark.parametrize(
    ("built", "rebuilt", "status"),
    [
        (dict.fromkeys(NAMES, b"same"), dict.fromkeys(NAMES, b"same"), 0),
        (dict.fromkeys(NAMES, b"same"), {NAMES[0]: b"same", NAMES[1]: b"other"}, 1),
        (dict.fromkeys(NAMES, b"same"), {NAMES[0]: b"same"}, 1),
        ({"notes.txt": b""}, {"notes.txt": b""}, 1),
    ],
    ids=["equal", "one-differs", "one-is-missing", "no-packages"],
)
def test_only_two_equal_payloads_pass(
    tmp_path: Path, built: dict[str, bytes], rebuilt: dict[str, bytes], status: int
) -> None:
    """The record holds both digests of every file and the verdict the exit status repeats."""
    record = tmp_path / "record.json"
    folders = [_payload(tmp_path / "a", built), _payload(tmp_path / "b", rebuilt)]
    assert main([*map(str, folders), "--commit", "c0ffee", "--record", str(record)]) == status
    found = json.loads(record.read_text(encoding="utf-8"))
    assert found["commit"] == "c0ffee"
    assert found["reproduced"] is (status == 0)

    def digest(contents: dict[str, bytes], name: str) -> str | None:
        return hashlib.sha256(contents[name]).hexdigest() if name in contents else None

    assert found["files"] == [
        {"name": name, "built": digest(built, name), "rebuilt": digest(rebuilt, name)}
        for name in sorted(set(built) | set(rebuilt))
        if name in NAMES
    ]
